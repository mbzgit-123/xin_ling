# -*- coding: utf-8 -*-
"""应用编排层：工具调用 Agent（LangChain create_agent，底层 LangGraph）。

把 HybridAgent 写死的「先双路召回 → 再生成」流水线，升级为让 LLM 自主决策的
ReAct 循环：LLM 根据问题自己决定查不查、查哪个（文献 / 图谱）、查几次，甚至
不查直接答。多跳问题也能「先查图谱、再根据图谱结果决定查哪篇文献」。

底层复用现有领域能力：MilvusVectorStore（文献检索）、NL2Cypher（图谱查询）、
FactGuardrail（事实护栏，作为最后一道安全网，不在工具里，防止 Agent 跳过核验）。
"""

import os
from typing import List
from langchain_core.messages import ToolMessage
from langchain.agents import create_agent
from contexts.medical_qa.application.tools import build_tools
from contexts.medical_qa.config import MILVUS_CONFIG
from contexts.medical_qa.domain.guardrail.fact_guardrail import FactGuardrail
from contexts.medical_qa.domain.graph.nl2cypher import NL2Cypher
from contexts.medical_qa.infrastructure.graph import Neo4jGraph
from contexts.medical_qa.infrastructure.vectorstore import MilvusVectorStore, prepare_documents
from contexts.medical_qa.infrastructure.llm import OpenAILlm, create_llm

# SYSTEM_PROMPT = (
#     "你是严谨的医学助手。你有「知识图谱查询」「文献检索」两个工具，"
#     "绝大多数问题只需要其中一个，务必只调用最相关的那一个，不要为了保险同时调用两个。\n"
#     "判断规则：\n"
#     "1. 问「某个具体事物的属性或关系」——如某病的症状、某药的功效/禁忌、某病的并发症、"
#     "该挂什么科室、该吃什么或忌什么——只调用「知识图谱查询」。\n"
#     "2. 问「需要文献论述的开放问题」——如某病怎么治疗、怎么预防、诊断标准、病因机制、"
#     "最新研究进展——只调用「文献检索」。\n"
#     "3. 只有问题同时明确包含以上两类（如既问治疗原理、又问并发症）时，才两个都调用。\n"
#     "4. 若先调用的工具没有返回有效结果（如「未检索到与当前问题相关的文献」「图谱查询无结果」"
#     "或「暂时不可用」），再降级调用另一个工具；若两个工具都没有结果，如实说明无法回答。\n"
#     "5. 问候、闲聊、常识或非医学问题——不调用任何工具，直接回答。\n"
#     "示例：\n"
#     "- 「高血压有什么症状」→ 只调用知识图谱查询\n"
#     "- 「高血压怎么治疗、如何预防」→ 只调用文献检索\n"
#     "- 「黄连有什么功效」→ 只调用知识图谱查询；若图谱无结果，再调用文献检索\n"
#     "- 「你好」→ 不调用\n"
#     "优先依据工具返回的信息回答；工具无结果或不可用时如实说明，不要编造不真实的信息。"
# )


# 允许多跳
SYSTEM_PROMPT = (
    "你是严谨的医学助手。你有「知识图谱查询」「文献检索」两个工具，"
    "绝大多数问题只需要其中一个，务必只调用最相关的那一个，不要为了保险同时调用两个。\n"
    "判断规则：\n"
    "1. 问「某个具体事物的属性或关系」——如某病的症状、某药的功效/禁忌、某病的并发症、"
    "该挂什么科室、该吃什么或忌什么——只调用「知识图谱查询」。\n"
    "2. 问「需要文献论述的开放问题」——如某病怎么治疗、怎么预防、诊断标准、病因机制、"
    "最新研究进展——只调用「文献检索」。\n"
    "3. 只有问题同时明确包含以上两类（如既问治疗原理、又问并发症）时，才两个都调用。\n"
    "4. 若先调用的工具没有返回有效结果（如「未检索到与当前问题相关的文献」「图谱查询无结果」"
    "或「暂时不可用」），再降级调用另一个工具；若两个工具都没有结果，如实说明无法回答。\n"
    "5. 问候、闲聊、常识或非医学问题——不调用任何工具，直接回答。\n"
    "示例：\n"
    "- 「高血压有什么症状」→ 只调用知识图谱查询\n"
    "- 「高血压怎么治疗、如何预防」→ 只调用文献检索\n"
    "- 「黄连有什么功效」→ 只调用知识图谱查询；若图谱无结果，再调用文献检索\n"
    "- 「你好」→ 不调用\n"
    "优先依据工具返回的信息回答；工具无结果或不可用时如实说明，不要编造不真实的信息。"
    "6. 比较、筛选或需要两步推理的问题（如「治疗高血压的药里哪种副作用最小」）允许按顺序多次调用工具："
    "先用知识图谱查询拿到候选实体（如药物列表），再针对这些实体查询其属性（副作用、禁忌等），"
    "最后比较后作答，不要凭记忆直接给结论。\n"
)


class ToolCallingAgent:
    """LLM 自主决策调工具的 ReAct 问答机器人（文献检索 + 图谱查询 + 事实护栏）。"""

    def __init__(self, enable_guardrail: bool = True):
        print("初始化 RAG 向量库 ......")
        self.store = MilvusVectorStore()  # 初始化 向量库
        if os.path.exists(MILVUS_CONFIG["uri"]):
            print("加载已存在的向量库 ......")
            self.store.load()  # 要查询的时候 需要先加载load
        else:
            print("未检测到向量库，正在从 PDF 文献构建索引（首次运行较慢）......")
            docs = prepare_documents()
            print(f"共 {len(docs)} 条文献切片")
            self.store.create(docs, drop_old=True)

        print("初始化 NL2Cypher 图谱通道 ......")
        self.nl2cypher = NL2Cypher(llm=OpenAILlm(), graph=Neo4jGraph())

        print("初始化工具调用 Agent（LangChain create_agent）......")
        # 较低温度，减少乱调工具的幻觉；create_agent 内部会自动绑定工具
        self.llm = create_llm(temperature=0.1)
        # 创建Agent
        self.agent = create_agent(  # 使用langchain.agents.create_agent
            self.llm,  # 给定大模型
            build_tools(self.store, self.nl2cypher),
            system_prompt=SYSTEM_PROMPT,
        ).with_config({"recursion_limit": 10})
        # 递归调用次数 防止死循环
        # 在你感觉不会出现多跳的时候是否要设定呢？
        # 建议设定：要做防御编程 增加代码鲁棒性
        # 事实护栏
        self.enable_guardrail = enable_guardrail
        if enable_guardrail:
            print("初始化事实护栏 ......")
            self.guardrail = FactGuardrail(OpenAILlm())

    def _collect_tool_context(self, messages: List) -> str:
        """从 ReAct 的完整 messages 历史中提取所有 ToolMessage 内容，拼接成护栏上下文。"""
        parts = []
        for msg in messages:
            if isinstance(msg, ToolMessage) and msg.content:
                parts.append(msg.content)
        return "\n\n".join(parts)

    def _guard(self, answer: str, context: str) -> str:
        """事实护栏：无依据时在答案后追加提醒。无上下文时自动跳过。"""
        if not self.enable_guardrail or not context:
            return answer
        verdict = self.guardrail.check(answer, context)
        if verdict.get("grounded"):
            return answer
        unsupported = verdict.get("unsupported") or []
        items = "、".join(unsupported[:5])
        note = "\n\n（提醒：以上回答中部分内容"
        if items:
            note += f"（{items}）"
        note += "在当前知识库中未找到直接依据，请谨慎参考。）"
        return answer + note

    def chat_main(self, sentence: str) -> str:
        # 1. ReAct 循环：LLM 自主决定调哪个工具（可多次往返），最终生成答案
        result = self.agent.invoke(
            {"messages": [("user", sentence)]}, config={"recursion_limit": 10}
        )
        # print("result:", result)
        messages = result["messages"]
        answer = messages[-1].content if messages else ""
        # 2. 事实护栏：若 Agent 全程没调工具（如纯问候），context 为空，护栏自动跳过
        tool_context = self._collect_tool_context(messages)
        return self._guard(answer, tool_context)
