# -*- coding: utf-8 -*-
"""应用编排层：NL2Cypher 图谱问答 Agent（主路径 NL2Cypher + 旧流水线兜底）。"""

from contexts.medical_qa.domain.graph.nl2cypher import NL2Cypher
from contexts.medical_qa.fallback.robot_qwen import xing_lin
from contexts.medical_qa.infrastructure.graph import Neo4jGraph
from contexts.medical_qa.infrastructure.llm import OpenAILlm


class NL2CypherAgent:
    """NL2Cypher 主路径 + 旧流水线兜底的混合问答机器人。"""

    def __init__(self):
        print("初始化 NL2Cypher 引擎 ......")
        #  - 能查到图谱结果时："\n".join(final_answers) 也是直接返回原始答案，同样不经过 LLM 增强
        self.nl2cypher = NL2Cypher(llm=OpenAILlm(), graph=Neo4jGraph())
        print("初始化旧流水线（兜底）......")
        # - 只有查不到结果时：才调用 _generate_by_llm() 让大模型纯生成兜底回答
        self.fallback = xing_lin()

    def chat_main(self, sentence):
        # 1. NL2Cypher 主路径：生成 -> 校验 -> 执行 -> 格式化
        result = self.nl2cypher.answer(sentence)
        if result["validated"] and result["answer"]:
            return result["answer"]

        # 2. 兜底：旧流水线（规则拼 Cypher + 大模型兜底）
        return self.fallback.chat_main(sentence)
