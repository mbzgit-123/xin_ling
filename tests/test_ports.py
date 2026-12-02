# -*- coding: utf-8 -*-
"""
端口-适配器独立测试（不依赖 DeepSeek / Neo4j）

用 FakeLLM / FakeGraphStore 注入，验证 FactGuardrail 与 NL2Cypher
通过端口工作，证明领域层已脱离对 infrastructure 的直接依赖。

运行方式（项目根目录）：python -m tests.test_ports
"""
from contexts.medical_qa.domain.guardrail.fact_guardrail import FactGuardrail
from contexts.medical_qa.domain.graph.nl2cypher import NL2Cypher


class FakeLLM:
    """模拟 LLM 端口：可预设返回文本或抛异常。"""

    def __init__(self, reply="", exc=None):
        self.reply = reply
        self.exc = exc
        self.calls = []

    def complete(self, system, user, temperature=0.0, max_tokens=2048):
        self.calls.append((system, user, temperature, max_tokens))
        if self.exc:
            raise self.exc
        return self.reply


class FakeGraphStore:
    """模拟 GraphStore 端口：可预设查询结果 / explain 或 query 抛异常。"""

    def __init__(self, rows=None, explain_exc=None, query_exc=None):
        self.rows = rows or []
        self.explain_exc = explain_exc
        self.query_exc = query_exc
        self.queries = []
        self.closed = False

    def query(self, cypher):
        self.queries.append(cypher)
        if self.query_exc:
            raise self.query_exc
        return self.rows

    def explain(self, cypher):
        if self.explain_exc:
            raise self.explain_exc

    def close(self):
        self.closed = True


def main():
    # ---- FactGuardrail：grounded=true ----
    llm = FakeLLM(reply='{"grounded": true, "unsupported": [], "reason": "有据可依"}')
    g = FactGuardrail(llm)
    v = g.check("感冒会发烧", "感冒的症状包括发烧")
    assert v["grounded"] is True, f"grounded 应为 True，实际: {v}"

    # ---- FactGuardrail：grounded=false + unsupported ----
    llm = FakeLLM(
        reply='{"grounded": false, "unsupported": ["A", "B"], "reason": "无依据"}'
    )
    g = FactGuardrail(llm)
    v = g.check("答案", "上下文")
    assert v["grounded"] is False, f"grounded 应为 False，实际: {v}"
    assert v["unsupported"] == ["A", "B"], f"unsupported 应保留，实际: {v}"

    # ---- FactGuardrail：空上下文跳过，不调 LLM ----
    llm = FakeLLM()
    g = FactGuardrail(llm)
    v = g.check("答案", "")
    assert v["grounded"] is True, f"空上下文应放行，实际: {v}"
    assert llm.calls == [], f"空上下文不应调用 LLM，实际调用 {len(llm.calls)} 次"

    # ---- FactGuardrail：LLM 返回非法 JSON 降级放行 ----
    llm = FakeLLM(reply="这不是 JSON")
    g = FactGuardrail(llm)
    v = g.check("答案", "上下文")
    assert v["grounded"] is True, f"解析失败应降级放行，实际: {v}"

    # ---- NL2Cypher：完整流程成功 ----
    llm = FakeLLM(reply="MATCH (d:Disease) WHERE d.name='感冒' RETURN d.name")
    graph = FakeGraphStore(rows=[{"d.name": "感冒"}])
    n = NL2Cypher(llm=llm, graph=graph)
    r = n.answer("感冒是什么")
    assert r["validated"] is True, f"应校验通过，实际: {r['errors']}"
    assert r["answer"] == "感冒", f"应格式化出答案，实际: {r['answer']}"

    # ---- NL2Cypher：破坏性 Cypher 被拒绝 ----
    llm = FakeLLM(reply="DROP ALL")
    graph = FakeGraphStore()
    n = NL2Cypher(llm=llm, graph=graph)
    r = n.answer("删库")
    assert r["validated"] is False, f"破坏性语句应被拒绝，实际: {r}"
    assert any("DROP" in e for e in r["errors"]), f"应报告破坏性关键字，实际: {r['errors']}"

    # ---- NL2Cypher：执行失败降级 ----
    llm = FakeLLM(reply="MATCH (d:Disease) RETURN d.name")
    graph = FakeGraphStore(query_exc=RuntimeError("neo4j down"))
    n = NL2Cypher(llm=llm, graph=graph)
    r = n.answer("感冒")
    assert r["validated"] is False, f"执行失败应标记 invalid，实际: {r}"
    assert any("执行失败" in e for e in r["errors"]), f"应携带执行失败信息，实际: {r['errors']}"

    # ---- NL2Cypher：close 委托给 graph ----
    graph = FakeGraphStore()
    n = NL2Cypher(llm=FakeLLM(), graph=graph)
    n.close()
    assert graph.closed is True, "close 应委托给 graph.close()"

    print("\n[OK] 端口-适配器：FactGuardrail / NL2Cypher 脱离基础设施依赖验证通过")


if __name__ == "__main__":
    main()
