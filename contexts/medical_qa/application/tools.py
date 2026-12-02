# -*- coding: utf-8 -*-
"""应用编排层：工具调用 Agent 的工具集合。

把底层领域能力包装成 LangChain 的 @tool，供 ReAct Agent 自主调用：

- search_documents：包装 MilvusVectorStore.search()，返回带出处的可读文本
- query_knowledge_graph：包装 NL2Cypher.answer()，返回结构化事实文本

通过 build_tools(store, nl2cypher) 依赖注入实例，便于单元测试 mock 掉 Milvus / Neo4j。
"""

from langchain_core.tools import tool

from contexts.medical_qa.config import RETRIEVAL_MODE

# 文献检索的相关性阈值（dense 余弦相似度，范围 [-1, 1]）
# 宁可高一点，因为宁可不回答不能回答错
SEARCH_SCORE_THRESHOLD = 0.65


def build_tools(store, nl2cypher):
    """构建两个工具：文献检索 + 图谱查询。
    参数：
        store: MilvusVectorStore 实例（提供 search(query, k) -> List[Document]）
        nl2cypher: NL2Cypher 实例（提供 answer(question) -> Dict）

    返回： [search_documents, query_knowledge_graph]
    """

    @tool
    def search_documents(query: str, k: int = 5) -> str:
        """在医学文献向量库中检索与 query 语义相关的文档片段。

        适合回答需要医学文献依据的问题（如疾病表现、诊治、预防等）。
        返回带出处（来源文件 + 页码）与相似度分数的可读文本；
        未命中、相关性不足或检索不可用时返回说明。
        """
        try:
            # hybrid 模式下融合分数是逐查询的相对分数（约 [0,1]），绝对阈值会误杀相关文档，
            # 故仅 dense 模式按 SEARCH_SCORE_THRESHOLD 过滤；hybrid 纯 top-k 保召回，
            # 是否可信交由事实护栏 / LLM 判断
            threshold = SEARCH_SCORE_THRESHOLD if RETRIEVAL_MODE == "dense" else None
            docs = store.search(query, k=k, score_threshold=threshold)
        except Exception as e:  # noqa: BLE001 —— 检索不可用时只降级，不崩溃
            return f"文献检索暂时不可用（{e}）"

        if not docs:
            return "未检索到与当前问题相关的文献。"

        parts = []
        for doc in docs:
            source = doc.metadata.get("source", "未知来源")
            page = doc.metadata.get("page", "?")
            score = doc.metadata.get("score")
            score_text = f" | 相似度 {score}" if score is not None else ""
            parts.append(
                f"【来源: {source} 第{page}页{score_text}】\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(parts)

    @tool
    def query_knowledge_graph(question: str) -> str:
        """查询医学知识图谱，获取结构化事实（如疾病的症状、用药、饮食、并发症、科室等关系）。
        适合回答需要精确关系 / 多跳推理的问题。返回结构化事实文本；
        校验失败、无结果或图谱不可用时返回说明，并附带原因摘要。
        """
        try:
            result = nl2cypher.answer(question)
        except Exception as e:  # noqa: BLE001 —— 图谱不可用时只降级，不崩溃
            return f"图谱查询暂时不可用（{e}）"

        if result.get("validated") and result.get("answer"):
            return result["answer"]

        errors = result.get("errors") or []
        reason = (
            "；".join(str(e) for e in errors[:3]) if errors else "未查到相关实体或关系"
        )
        return f"图谱查询无结果（原因：{reason}）"

    return [search_documents, query_knowledge_graph]
