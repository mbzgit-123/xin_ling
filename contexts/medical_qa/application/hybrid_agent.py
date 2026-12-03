# -*- coding: utf-8 -*-
"""应用编排层：双路融合问答 Agent（RAG 召回 + NL2Cypher 图谱 → DeepSeek 生成 → 事实护栏）。"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from contexts.medical_qa.application.rag_agent import RAGAgent
from contexts.medical_qa.domain.guardrail.fact_guardrail import FactGuardrail
from contexts.medical_qa.domain.graph.nl2cypher import NL2Cypher
from contexts.medical_qa.infrastructure.graph import Neo4jGraph
from contexts.medical_qa.infrastructure.llm import OpenAILlm, create_llm

SYSTEM_PROMPT = (
    "你是一个非常得力的医学助手。你会综合「知识图谱查询结果」和「向量检索到的医学文档」"
    "两路信息来回答用户问题。回答要严谨准确，优先依据提供的信息；若信息不足，"
    "就直接说不知道，坦诚说明，不要编造不真实的信息。"
)

USER_PROMPT_TEMPLATE = """请根据下面两路信息回答用户问题。

一、知识图谱查询结果（结构化事实，若为空则写「无」）：
<graph_facts>
{graph_facts}
</graph_facts>

二、向量检索到的医学文档（语义相关文本，若为空则写「无」）：
<context>
{context}
</context>

用户问题：
<question>
{question}
</question>

请给出清晰、准确的中文回答。"""


class HybridAgent:
    """RAG + 图谱双路召回、DeepSeek 融合生成、事实护栏的问答机器人。"""

    def __init__(self, enable_guardrail: bool = True):
        print("初始化 RAG 召回通道 ......")
        self.rag = RAGAgent()

        print("初始化 NL2Cypher 图谱通道 ......")
        self.nl2cypher = NL2Cypher(llm=OpenAILlm(), graph=Neo4jGraph())

        print("初始化融合生成模型 ......")
        self.llm = create_llm()
        self.chain = (
            ChatPromptTemplate.from_messages(  # 准备提示词
                [
                    ("system", SYSTEM_PROMPT),
                    ("human", USER_PROMPT_TEMPLATE),
                ]
            )
            | self.llm  # 调用大模型生成内容
            | StrOutputParser()  # 格式化处理
        )

        self.enable_guardrail = enable_guardrail
        if enable_guardrail:
            print("初始化事实护栏 ......")
            self.guardrail = FactGuardrail(OpenAILlm())

    def _graph_recall(self, question: str):
        """图谱召回：返回 (结构化事实文本, 是否可用)。失败时降级为空。"""
        try:
            result = self.nl2cypher.answer(question)
            if result.get("validated") and result.get("answer"):
                return result["answer"], True
            return "", False
        except Exception as e:  # noqa: BLE001 —— 图谱不可用时只降级，不阻塞
            print(f"[图谱召回失败] {e}")
            return "", False

    def _fuse(self, rag_context: str, graph_facts: str) -> str:
        """拼接两路上下文供护栏核查。"""
        parts = []
        if graph_facts:
            """【知识图谱事实】
            感冒灵;布洛芬
            """
            parts.append(f"【知识图谱事实】\n{graph_facts}")
        if rag_context:
            parts.append(f"【检索文档】\n{rag_context}")
        return "\n\n".join(parts)

    def _guard(self, answer: str, context: str) -> str:
        """事实护栏：无依据时在答案后追加提醒。"""
        # 检查启用  默认是启用的  同时  context
        if not self.enable_guardrail or not context:
            return answer
        verdict = self.guardrail.check(answer, context)
        # 检查答案是否有依据
        if verdict.get("grounded"):
            return answer
        # 提取无依据的内容
        unsupported = verdict.get("unsupported") or []
        # 提取五条 避免太长
        items = "、".join(unsupported[:5])
        note = "\n\n（提醒：以上回答中部分内容"
        if items:
            note += f"（{items}）"
        note += "在当前知识库中未找到直接依据，请谨慎参考。）"
        return answer + note

    def chat_main(self, sentence: str) -> str:
        # 1. 双路召回  但是召回的内容可能暂时不太好 因为 切片的时候还没细致去处理 比如pdf 的双栏处理等
        rag_context = self.rag.recall(sentence)  # rag链路的召回
        graph_facts, _ = self._graph_recall(sentence)  # 图谱的召回

        # 2. 融合生成（大模型生成）
        # 最终得到的 answer 就是根据双路召回的知识 生成的内容（）
        answer = self.chain.invoke(
            {
                "graph_facts": graph_facts or "无",  # 传递给大模型的内容
                "context": rag_context or "无",  # 传递给大模型的内容
                "question": sentence,  # 传递给大模型的内容
            }
        )

        # 3. 事实护栏 ，检测 大模型生成的内容是否有依据
        return self._guard(answer, self._fuse(rag_context, graph_facts))
