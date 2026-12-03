# -*- coding: utf-8 -*-
"""应用编排层：NL2Cypher 图谱问答 Agent（主路径 NL2Cypher + LLM 增强生成 + 旧流水线兜底）。"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from contexts.medical_qa.domain.graph.nl2cypher import NL2Cypher
from contexts.medical_qa.fallback.robot_qwen import xing_lin
from contexts.medical_qa.infrastructure.graph import Neo4jGraph
from contexts.medical_qa.infrastructure.llm import OpenAILlm, create_llm

SYSTEM_PROMPT = (
    "你是一个非常得力的健康问答助手。你会依据「知识图谱查询结果」来回答用户问题。"
    "回答要严谨准确，优先依据提供的信息；若信息不足，不能编造事实，坦诚说明，不要编造不真实的信息。"
)

USER_PROMPT_TEMPLATE = """请根据下面知识图谱查询到的结构化事实回答用户问题。
知识图谱查询结果（结构化事实，若为空则写「无」）：
<graph_facts>
{graph_facts}
</graph_facts>

用户问题：
<question>
{question}
</question>

请给出清晰、准确的中文回答。"""


class NL2CypherAgent:
    """NL2Cypher 主路径 + LLM 增强生成 + 旧流水线兜底的混合问答机器人。"""

    def __init__(self):
        print("初始化 NL2Cypher 引擎 ......")
        self.nl2cypher = NL2Cypher(llm=OpenAILlm(), graph=Neo4jGraph())

        print("初始化图谱结果增强生成模型 ......")
        self.llm = create_llm()
        self.chain = (
            ChatPromptTemplate.from_messages(  # 准备提示词
                [
                    ("system", SYSTEM_PROMPT),
                    ("human", USER_PROMPT_TEMPLATE),
                ]
            )
            | self.llm  # 调用大模型
            | StrOutputParser()  # 格式化输出
        )

        print("初始化旧流水线（兜底）......")
        self.fallback = xing_lin()

    def chat_main(self, sentence):
        # 1. NL2Cypher 主路径：生成 -> 校验 -> 执行 -> 格式化（得到结构化事实）
        result = self.nl2cypher.answer(sentence)
        if result["validated"] and result["answer"]:
            # 2. 图谱结果经 LLM 增强生成最终答案
            return self.chain.invoke(
                {
                    "graph_facts": result["answer"],
                    "question": sentence,
                }
            )

        # 3. 兜底：旧流水线（规则拼 Cypher + 大模型兜底）
        return self.fallback.chat_main(sentence)
