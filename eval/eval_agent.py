# -*- coding: utf-8 -*-
"""杏林医疗 AI 问答系统 —— 端到端评测脚本。

功能：
  1. 读取 JSON 评测集（默认 eval/eval_set.json）
  2. 按模式实例化 Agent（hybrid/rag/nl2cypher/agent），逐题调用 chat_main
  3. 记录：延迟、失败、护栏触发、关键事实命中（确定性子串匹配）
  4. 可选 LLM-as-judge（DeepSeek）：对准确性 1~5 打分 + 幻觉判定
  5. 输出逐题明细 + 按类型聚合的汇总表，并落盘结果 JSON

用法（在项目根目录「杏林/」下运行，因为 config.py 用相对 CWD 路径）：
    python -m eval.eval_agent --modes hybrid rag            # 双模式对比（默认 hybrid）
    python -m eval.eval_agent --modes hybrid --no-judge     # 只测延迟/失败/事实命中，不花 judge token
    python -m eval.eval_agent --modes agent --limit 5       # 只跑前 5 题
    python -m eval.eval_agent --eval-set eval/my_set.json   # 指定评测集
"""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

from contexts.medical_qa.infrastructure.llm import OpenAILlm
from contexts.medical_qa.interfaces.cli import _build_agent

GUARDRAIL_MARKER = "请谨慎参考"
DEFAULT_EVAL_SET = Path(__file__).resolve().parent / "eval_set.json"

JUDGE_SYSTEM = (
    "你是一个严格的医学问答测评员。你的任务是：根据「标准答案」与「关键事实点」，"
    "对「候选答案」的准确性、完整性、事实性进行打分。只输出 JSON，不要输出多余文字。"
)

JUDGE_USER = """请测评下面的候选答案。

<用户问题>
{question}
</用户问题>

<标准答案>
{reference}
</标准答案>

<关键事实点>
{key_facts}
</关键事实点>

<候选答案>
{answer}
</候选答案>

要求：
1. 逐条判断每个关键事实点是否在候选答案中被正确提及（语义一致即可，不要求逐字相同）。
2. 判断候选答案是否包含标准答案之外、可能不实的医学断言（即幻觉）。
3. 给出综合评分（1~5 的整数）：
   5 = 关键事实点全部命中且无幻觉
   4 = 大部分命中、无幻觉，或有少量遗漏
   3 = 部分命中、有遗漏或轻微不实
   2 = 命中很少或明显错误
   1 = 答非所问或严重错误
4. 只输出一个 JSON 对象，格式如下：
{{"score": 5, "matched_facts": ["命中的事实1"], "hallucination": false, "comment": "一句话说明"}}
"""


def _strip_fence(text: str) -> str:
    """清理 LLM 可能输出的 markdown 代码块包裹。"""
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
        t = t.strip()
    return t


def load_eval_set(path: str) -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["questions"]


def _fact_match(key_facts: list, answer: str):
    """确定性子串匹配：命中数、总事实点数。语义同义改写会漏判，属召回下界。"""
    matched = [f for f in key_facts if f and f in answer]
    return matched, len(key_facts)


def _judge_llm(judge_llm, question, reference, key_facts, answer) -> dict:
    key_facts_text = "、".join(key_facts) if key_facts else "（无）"
    user = JUDGE_USER.format(
        question=question,
        reference=reference,
        key_facts=key_facts_text,
        answer=answer,
    )
    raw = judge_llm.complete(JUDGE_SYSTEM, user, temperature=0.0)
    return json.loads(_strip_fence(raw))


def _close_agent(agent) -> None:
    """尽力关闭内部持有的 Neo4j driver / 旧流水线资源。"""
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


def run_mode(mode: str, questions: list, judge_llm, use_judge: bool) -> list:
    print(f"\n{'=' * 60}\n模式：{mode}\n{'=' * 60}")
    agent = _build_agent(mode)
    results = []
    for item in questions:
        qid = item["id"]
        qtype = item.get("type", "未分类")
        question = item["question"]
        reference = item.get("reference", "")
        key_facts = item.get("key_facts", []) or []

        rec = {
            "id": qid,
            "type": qtype,
            "question": question,
            "reference": reference,
            "key_facts": key_facts,
            "answer": "",
            "latency_s": None,
            "ok": False,
            "error": None,
            "guardrail": False,
            "matched_facts": [],
            "total_facts": len(key_facts),
            "fact_recall": None,
            "score": None,
            "hallucination": None,
            "judge_error": None,
        }

        start = time.perf_counter()
        try:
            answer = agent.chat_main(question)
            rec["answer"] = answer or ""
            rec["ok"] = True
            rec["guardrail"] = GUARDRAIL_MARKER in answer
        except Exception as e:  # noqa: BLE001 —— 单题失败不中断整个评测
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["latency_s"] = round(time.perf_counter() - start, 3)

        matched, total = _fact_match(key_facts, rec["answer"])
        rec["matched_facts"] = matched
        if total:
            rec["fact_recall"] = round(len(matched) / total, 3)

        if use_judge and rec["ok"] and rec["answer"]:
            try:
                verdict = _judge_llm(
                    judge_llm, question, reference, key_facts, rec["answer"]
                )
                score_raw = verdict.get("score")
                rec["score"] = int(score_raw) if isinstance(score_raw, (int, float)) else None
                rec["hallucination"] = bool(verdict.get("hallucination", False))
            except Exception as e:  # noqa: BLE001 —— judge 失败不影响已采集指标
                rec["judge_error"] = f"{type(e).__name__}: {e}"

        results.append(rec)
        status = "OK" if rec["ok"] else "FAIL"
        print(
            f"  [{qid}] {qtype}  {status}  {rec['latency_s']}s  "
            f"score={rec['score']}  recall={rec['fact_recall']}"
        )
    _close_agent(agent)
    return results


def _pct(part, whole) -> float:
    return round(100.0 * part / whole, 1) if whole else 0.0


def summarize(results: list) -> dict:
    n = len(results)
    ok = [r for r in results if r["ok"]]
    n_ok = len(ok)

    lat = sorted(r["latency_s"] for r in ok if r["latency_s"] is not None)
    avg_lat = round(sum(lat) / len(lat), 3) if lat else 0.0
    idx = min(len(lat) - 1, math.ceil(0.95 * len(lat)) - 1)
    p95_lat = round(lat[idx], 3) if lat else 0.0

    matched = sum(len(r["matched_facts"]) for r in results)
    total_facts = sum(r["total_facts"] for r in results)
    guard = sum(1 for r in ok if r["guardrail"])
    scores = [r["score"] for r in results if r["score"] is not None]
    halluc = sum(1 for r in results if r["hallucination"] is True)
    n_judged = sum(1 for r in results if r["score"] is not None)

    summary = {
        "n_total": n,
        "n_success": n_ok,
        "n_fail": n - n_ok,
        "failure_rate": _pct(n - n_ok, n),
        "avg_latency_s": avg_lat,
        "p95_latency_s": p95_lat,
        "fact_recall": round(matched / total_facts, 3) if total_facts else None,
        "guardrail_rate": _pct(guard, n_ok),
        "avg_score": round(sum(scores) / len(scores), 2) if scores else None,
        "hallucination_rate": _pct(halluc, n_judged) if n_judged else None,
    }

    per_type = {}
    for r in results:
        per_type.setdefault(r["type"], []).append(r)
    summary["per_type"] = {}
    for t, rs in per_type.items():
        t_ok = [r for r in rs if r["ok"]]
        t_scores = [r["score"] for r in rs if r["score"] is not None]
        t_matched = sum(len(r["matched_facts"]) for r in rs)
        t_total = sum(r["total_facts"] for r in rs)
        summary["per_type"][t] = {
            "n": len(rs),
            "avg_score": round(sum(t_scores) / len(t_scores), 2) if t_scores else None,
            "fact_recall": round(t_matched / t_total, 3) if t_total else None,
            "failure_rate": _pct(len(rs) - len(t_ok), len(rs)),
        }
    return summary


def print_summary(mode: str, summary: dict) -> None:
    print(f"\n--- 汇总：{mode} ---")
    print(
        f"  题目数 {summary['n_total']}  |  成功 {summary['n_success']}  |  "
        f"失败 {summary['n_fail']} ({summary['failure_rate']}%)"
    )
    print(f"  平均延迟 {summary['avg_latency_s']}s  |  P95 {summary['p95_latency_s']}s")
    if summary["fact_recall"] is not None:
        print(f"  关键事实召回率 {summary['fact_recall']}")
    print(f"  护栏触发率 {summary['guardrail_rate']}%")
    if summary["avg_score"] is not None:
        print(
            f"  平均分(1~5) {summary['avg_score']}  |  "
            f"幻觉率 {summary['hallucination_rate']}%"
        )
    print("  按类型：")
    for t, m in summary["per_type"].items():
        print(
            f"    - {t}: n={m['n']}  avg_score={m['avg_score']}  "
            f"recall={m['fact_recall']}  fail={m['failure_rate']}%"
        )


def main():
    parser = argparse.ArgumentParser(description="杏林医疗问答系统端到端评测")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["hybrid", "rag", "nl2cypher", "agent"],
        default=["hybrid"],
        help="要评测的模式，可多选做横向对比（默认 hybrid）",
    )
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_SET), help="评测集 JSON 路径")
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="关闭 LLM 打分，只测延迟/失败/事实命中（省 token）",
    )
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（0=全部）")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    questions = load_eval_set(args.eval_set)
    if args.limit:
        questions = questions[: args.limit]
    print(f"评测集共 {len(questions)} 题，来源：{args.eval_set}")

    judge_llm = None
    if not args.no_judge:
        print("初始化评测 LLM（DeepSeek）......")
        judge_llm = OpenAILlm()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for mode in args.modes:
        results = run_mode(mode, questions, judge_llm, not args.no_judge)
        summary = summarize(results)
        print_summary(mode, summary)
        out_path = out_dir / f"eval_result_{mode}_{ts}.json"
        out_path.write_text(
            json.dumps(
                {"mode": mode, "summary": summary, "detail": results},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  结果已保存：{out_path}")


if __name__ == "__main__":
    main()
