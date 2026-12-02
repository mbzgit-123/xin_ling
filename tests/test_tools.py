# -*- coding: utf-8 -*-
"""
工具层独立测试（不依赖 Milvus / Neo4j / DeepSeek）

用 mock 的 store / nl2cypher 验证两个工具的输入输出、空结果与异常降级。
运行方式（在项目根目录）：python -m tests.test_tools
"""
from contexts.medical_qa.application.tools import build_tools


class FakeDoc:
    """模拟 Milvus 召回的 Document。"""

    def __init__(self, content, source, page):
        self.page_content = content
        self.metadata = {"source": source, "page": page}


class FakeStore:
    """模拟 MilvusVectorStore：可预设返回文档或抛异常。"""

    def __init__(self, docs=None, exc=None):
        self.docs = docs or []
        self.exc = exc

    def search(self, query, k=5, score_threshold=None):
        if self.exc:
            raise self.exc
        return self.docs


class FakeNL2Cypher:
    """模拟 NL2Cypher：可预设返回结果或抛异常。"""

    def __init__(self, result=None, exc=None):
        self.result = result
        self.exc = exc

    def answer(self, question):
        if self.exc:
            raise self.exc
        return self.result


def main():
    # ---- 1. search_documents：正常返回带出处 ----
    store = FakeStore(
        docs=[
            FakeDoc("感冒常见症状包括流涕、咳嗽。", "感冒指南.pdf", 3),
            FakeDoc("发热时需多饮水、注意休息。", "发热指南.pdf", 7),
        ]
    )
    sd, _ = build_tools(store, FakeNL2Cypher())
    out = sd.invoke({"query": "感冒有什么症状", "k": 5})
    assert "【来源: 感冒指南.pdf 第3页】" in out, f"应包含来源出处，实际: {out}"
    assert "流涕" in out, f"应包含文档内容，实际: {out}"
    assert "【来源: 发热指南.pdf 第7页】" in out, f"应包含第二条出处，实际: {out}"

    # ---- 2. search_documents：空结果 ----
    sd_empty, _ = build_tools(FakeStore(docs=[]), FakeNL2Cypher())
    out = sd_empty.invoke({"query": "不存在的病"})
    assert out == "未检索到与当前问题相关的文献。", f"空结果应返回提示，实际: {out}"

    # ---- 3. search_documents：异常降级 ----
    sd_exc, _ = build_tools(
        FakeStore(exc=RuntimeError("milvus down")), FakeNL2Cypher()
    )
    out = sd_exc.invoke({"query": "感冒"})
    assert "文献检索暂时不可用" in out, f"异常应返回友好提示，实际: {out}"

    # ---- 4. query_knowledge_graph：validated 且非空 ----
    _, kg = build_tools(
        FakeStore(),
        FakeNL2Cypher(
            result={"validated": True, "answer": "感冒的症状有：流涕、咳嗽、发热。", "errors": []}
        ),
    )
    out = kg.invoke({"question": "感冒有什么症状"})
    assert out == "感冒的症状有：流涕、咳嗽、发热。", f"应返回事实文本，实际: {out}"

    # ---- 5. query_knowledge_graph：校验失败 ----
    _, kg_fail = build_tools(
        FakeStore(),
        FakeNL2Cypher(
            result={"validated": False, "answer": "", "errors": ["执行失败: 连接超时"]}
        ),
    )
    out = kg_fail.invoke({"question": "感冒"})
    assert "图谱查询无结果" in out, f"校验失败应返回无结果提示，实际: {out}"
    assert "连接超时" in out, f"应携带错误摘要，实际: {out}"

    # ---- 6. query_knowledge_graph：异常降级 ----
    _, kg_exc = build_tools(
        FakeStore(), FakeNL2Cypher(exc=RuntimeError("neo4j down"))
    )
    out = kg_exc.invoke({"question": "感冒"})
    assert "图谱查询暂时不可用" in out, f"异常应返回友好提示，实际: {out}"

    print("\n[OK] 工具层输入输出与降级行为验证通过")


if __name__ == "__main__":
    main()
