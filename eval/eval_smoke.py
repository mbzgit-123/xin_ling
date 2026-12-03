# -*- coding: utf-8 -*-
"""杏林医疗问答系统 —— 冒烟测试（真机端到端链路验证，不做 mock）。

定位：与 eval_agent.py（答案质量打分）、eval_retrieval.py（检索召回）不同，
本脚本只回答一个最朴素的问题——「系统现在能不能真机跑通」。

覆盖四个层次：
  1. 四模式冒烟：hybrid/rag/nl2cypher/agent 各跑一组代表问题（问候/单跳图谱/语义检索/多跳），
     验证「不崩 + 返回非空」，顺带记录延迟。
  2. Web 端点冒烟：/health 返 200、/v1/chat 正常出答案、缺 question 返 422（走 FastAPI TestClient）。
  3. 降级冒烟：Redis 缓存在线/离线均不崩；图谱执行失败（假 Neo4j 地址）被捕获、validated=False 不崩。
  4. 护栏冒烟：FactGuardrail.check() 对「明显幻觉答案」能返回结构化判定且不崩。

用法（在项目根目录「杏林/」下运行，因为 config.py 用相对 CWD 路径）：
    python -m eval.eval_smoke                              # 默认四模式 + Web + 降级 + 护栏
    python -m eval.eval_smoke --modes hybrid rag           # 只跑部分模式
    python -m eval.eval_smoke --skip-web --skip-degrade    # 跳过耗时/额外依赖的组
    python -m eval.eval_smoke --out-dir eval               # 结果 JSON 输出目录

说明：
  - 需要 DEEPSEEK_API_KEY 已设置、Milvus 索引已构建、Neo4j 可连（图谱题才依赖）。
  - 降级组用「指向 127.0.0.1:59999 的假 Neo4j」模拟图谱宕机，无需手动停库；
    如需验证「真停 Neo4j 后端到端降级」，直接停掉 Neo4j 再跑四模式冒烟即可。
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from contexts.medical_qa.interfaces.cli import _build_agent

GUARDRAIL_MARKER = "请谨慎参考"

# 代表问题：覆盖 问候 / 单跳图谱 / 语义检索(RAG) / 多跳 四类，与 eval_set 对齐
SMOKE_CASES = [
    ("问候", "你好"),
    ("单跳图谱", "感冒有什么症状？"),
    ("语义检索", "非侵入性迷走神经刺激如何改善脑卒中后上肢运动障碍？"),
    ("多跳", "高血压有哪些并发症？这些并发症有什么症状？"),
]


def _close_agent(agent) -> None:
    """尽力关闭内部持有的 Neo4j driver / 旧流水线资源，避免泄漏。"""
    for name in ("nl2cypher", "fallback"):
        obj = getattr(agent, name, None)
        if obj is not None and hasattr(obj, "close"):
            try:
                obj.close()
            except Exception:  # noqa: BLE001
                pass
    closer = getattr(agent, "close", None)
    if callable(closer):
        try:
            closer()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# 1. 四模式真机冒烟
# ---------------------------------------------------------------------------
def smoke_modes(modes) -> list:
    results = []
    for mode in modes:
        print(f"\n{'=' * 60}\n四模式冒烟：{mode}\n{'=' * 60}")
        agent = _build_agent(mode)
        for label, question in SMOKE_CASES:
            start = time.perf_counter()
            try:
                answer = agent.chat_main(question)
                latency = round(time.perf_counter() - start, 3)
                ok = bool(answer and answer.strip())
                actual = f"返回 {len(answer.strip())} 字 / {latency}s" if ok else "返回为空"
            except Exception as e:  # noqa: BLE001 —— 单题失败不中断冒烟
                latency = round(time.perf_counter() - start, 3)
                ok = False
                actual = f"{type(e).__name__}: {e}"
            results.append(
                {
                    "section": "四模式",
                    "case": f"[{mode}] {label}「{question}」",
                    "expected": "不抛异常且返回非空",
                    "actual": actual,
                    "pass": ok,
                }
            )
            print(f"  [{'PASS' if ok else 'FAIL'}] {label}  {actual}")
        _close_agent(agent)
    return results


# ---------------------------------------------------------------------------
# 2. Web 端点冒烟
# ---------------------------------------------------------------------------
def smoke_web() -> list:
    results = []
    try:
        from fastapi.testclient import TestClient
    except ImportError as e:  # noqa: BLE001 —— 缺依赖时给出明确结论而非崩溃
        results.append(
            {
                "section": "Web端点",
                "case": "依赖检查",
                "expected": "已安装 fastapi + httpx(TestClient)",
                "actual": f"缺少依赖: {e}",
                "pass": False,
            }
        )
        return results

    import contexts.medical_qa.interfaces.web as web_mod

    # 重置模块级全局，确保以 hybrid 默认模式干净启动
    web_mod._agent = None
    web_mod._cache_manager = None
    web_mod._mode = "hybrid"
    web_mod._use_cache = False

    print(f"\n{'=' * 60}\nWeb 端点冒烟（hybrid 模式）\n{'=' * 60}")
    try:
        with TestClient(web_mod.app) as client:
            r = client.get("/health")
            ok = r.status_code == 200 and r.json().get("status") == "ok"
            results.append(
                {
                    "section": "Web端点",
                    "case": "GET /health 返回 200 且 status=ok",
                    "expected": "200 + status=ok",
                    "actual": f"{r.status_code} + {r.json()}",
                    "pass": ok,
                }
            )
            print(f"  [{'PASS' if ok else 'FAIL'}] GET /health  {r.status_code} {r.json()}")

            r = client.post("/v1/chat", json={"question": "感冒有什么症状？"})
            data = r.json() if r.status_code == 200 else {}
            ok = r.status_code == 200 and bool(data.get("answer"))
            actual = (
                f"200 + answer({len(data.get('answer', ''))}字)"
                if ok
                else f"{r.status_code} + {data}"
            )
            results.append(
                {
                    "section": "Web端点",
                    "case": "POST /v1/chat 正常出答案",
                    "expected": "200 + answer 非空",
                    "actual": actual,
                    "pass": ok,
                }
            )
            print(f"  [{'PASS' if ok else 'FAIL'}] POST /v1/chat  {actual}")

            r = client.post("/v1/chat", json={})
            ok = r.status_code == 422
            results.append(
                {
                    "section": "Web端点",
                    "case": "POST /v1/chat 缺 question 字段",
                    "expected": "422 参数校验失败",
                    "actual": str(r.status_code),
                    "pass": ok,
                }
            )
            print(f"  [{'PASS' if ok else 'FAIL'}] 缺 question  {r.status_code}")
    except Exception as e:  # noqa: BLE001 —— lifespan 启动失败等
        results.append(
            {
                "section": "Web端点",
                "case": "整体（lifespan 启动 + 三请求）",
                "expected": "正常完成",
                "actual": f"{type(e).__name__}: {e}",
                "pass": False,
            }
        )
        print(f"  [FAIL] Web 冒烟整体异常  {type(e).__name__}: {e}")
    return results


# ---------------------------------------------------------------------------
# 3. 降级路径冒烟
# ---------------------------------------------------------------------------
def smoke_degrade() -> list:
    results = []
    print(f"\n{'=' * 60}\n降级路径冒烟\n{'=' * 60}")

    # 3.1 缓存降级：Redis 无论在线/离线，get_or_compute 都应返回计算结果而不崩
    from contexts.medical_qa.infrastructure.cache import redis_manager

    try:
        val = redis_manager.get_or_compute("__smoke_cache_degrade__", lambda: "SMOKE_OK")
        ok = val == "SMOKE_OK"
        results.append(
            {
                "section": "降级",
                "case": "Redis 缓存 get_or_compute 兜底直算",
                "expected": "返回计算结果 SMOKE_OK",
                "actual": f"返回 {val!r}",
                "pass": ok,
            }
        )
        print(f"  [{'PASS' if ok else 'FAIL'}] 缓存降级  {val!r}")
    except Exception as e:  # noqa: BLE001
        results.append(
            {
                "section": "降级",
                "case": "Redis 缓存 get_or_compute 兜底直算",
                "expected": "返回计算结果 SMOKE_OK",
                "actual": f"{type(e).__name__}: {e}",
                "pass": False,
            }
        )
        print(f"  [FAIL] 缓存降级  {type(e).__name__}: {e}")

    # 3.2 图谱降级：指向不可达地址，验证 NL2Cypher 执行失败被捕获、validated=False 不崩
    #     （HybridAgent._graph_recall 正是依赖这个 validated=False 来做「图谱失败只降级不阻塞」）
    from contexts.medical_qa.domain.graph.nl2cypher import NL2Cypher
    from contexts.medical_qa.infrastructure.graph import Neo4jGraph
    from contexts.medical_qa.infrastructure.llm import OpenAILlm

    bogus = {
        "uri": "neo4j://127.0.0.1:59999",
        "auth": ("neo4j", "x"),
        "database": "xinglin",
        "encrypted": False,
    }
    try:
        nl2c = NL2Cypher(llm=OpenAILlm(), graph=Neo4jGraph(config=bogus))
        r = nl2c.answer("感冒有什么症状？")
        ok = r.get("validated") is False and isinstance(r.get("errors", []), list)
        results.append(
            {
                "section": "降级",
                "case": "图谱执行失败降级不崩（假 Neo4j 地址）",
                "expected": "不抛异常，validated=False，errors 为列表",
                "actual": f"validated={r.get('validated')} errors={r.get('errors')}",
                "pass": ok,
            }
        )
        print(f"  [{'PASS' if ok else 'FAIL'}] 图谱降级  validated={r.get('validated')}")
        nl2c.close()
    except Exception as e:  # noqa: BLE001
        results.append(
            {
                "section": "降级",
                "case": "图谱执行失败降级不崩（假 Neo4j 地址）",
                "expected": "不抛异常，validated=False，errors 为列表",
                "actual": f"{type(e).__name__}: {e}",
                "pass": False,
            }
        )
        print(f"  [FAIL] 图谱降级  {type(e).__name__}: {e}")

    return results


# ---------------------------------------------------------------------------
# 4. 护栏冒烟
# ---------------------------------------------------------------------------
def smoke_guardrail() -> list:
    results = []
    print(f"\n{'=' * 60}\n护栏冒烟\n{'=' * 60}")
    from contexts.medical_qa.domain.guardrail.fact_guardrail import FactGuardrail
    from contexts.medical_qa.infrastructure.llm import OpenAILlm

    try:
        guard = FactGuardrail(OpenAILlm())
        verdict = guard.check(
            answer="阿司匹林可以治愈癌症。",
            context="阿司匹林具有解热、镇痛、抗炎作用，常用于缓解头痛、发热等症状。",
        )
        ok = isinstance(verdict, dict) and "grounded" in verdict
        results.append(
            {
                "section": "护栏",
                "case": "FactGuardrail.check() 对幻觉答案返回结构化判定",
                "expected": "返回含 grounded 字段的 dict",
                "actual": f"grounded={verdict.get('grounded')} unsupported={verdict.get('unsupported')}",
                "pass": ok,
            }
        )
        print(
            f"  [{'PASS' if ok else 'FAIL'}] 护栏 check()  grounded={verdict.get('grounded')}"
        )
    except Exception as e:  # noqa: BLE001
        results.append(
            {
                "section": "护栏",
                "case": "FactGuardrail.check() 对幻觉答案返回结构化判定",
                "expected": "返回含 grounded 字段的 dict",
                "actual": f"{type(e).__name__}: {e}",
                "pass": False,
            }
        )
        print(f"  [FAIL] 护栏 check()  {type(e).__name__}: {e}")
    return results


# ---------------------------------------------------------------------------
# 汇总输出
# ---------------------------------------------------------------------------
def print_table(results: list) -> None:
    n_pass = sum(1 for r in results if r["pass"])
    n_fail = len(results) - n_pass
    print(f"\n{'=' * 80}")
    print("冒烟测试通过表")
    print(f"{'=' * 80}")
    for i, r in enumerate(results, 1):
        flag = "PASS" if r["pass"] else "FAIL"
        print(f"\n[{i}] [{flag}] {r['section']} · {r['case']}")
        print(f"    期望: {r['expected']}")
        print(f"    实际: {r['actual']}")
    print(f"\n{'=' * 80}")
    print(f"通过 {n_pass} / 共 {len(results)}，失败 {n_fail}")
    if n_fail:
        print("失败用例：")
        for r in results:
            if not r["pass"]:
                print(f"  - {r['section']} · {r['case']}")


def main():
    parser = argparse.ArgumentParser(description="杏林医疗问答系统冒烟测试")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["hybrid", "rag", "nl2cypher", "agent"],
        default=["hybrid", "rag", "nl2cypher", "agent"],
        help="要冒烟的四模式子集（默认全部）",
    )
    parser.add_argument("--skip-web", action="store_true", help="跳过 Web 端点冒烟")
    parser.add_argument("--skip-degrade", action="store_true", help="跳过降级路径冒烟")
    parser.add_argument("--skip-guardrail", action="store_true", help="跳过护栏冒烟")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    print("杏林医疗问答系统 —— 冒烟测试")
    print(f"四模式：{args.modes}")

    results = []
    results += smoke_modes(args.modes)
    if not args.skip_web:
        results += smoke_web()
    if not args.skip_degrade:
        results += smoke_degrade()
    if not args.skip_guardrail:
        results += smoke_guardrail()

    print_table(results)

    n_pass = sum(1 for r in results if r["pass"])
    n_fail = len(results) - n_pass
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out_dir) / f"eval_result_smoke_{ts}.json"
    summary = {
        "n_total": len(results),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "pass_rate": round(n_pass / len(results), 3) if results else 0.0,
    }
    out_path.write_text(
        json.dumps(
            {"summary": summary, "results": results}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    print(f"\n结果已保存：{out_path}")

    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
