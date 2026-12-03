# -*- coding: utf-8 -*-
"""应用编排层：RAG 召回问答 Agent（Milvus 召回 + DeepSeek 生成）。"""

import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from contexts.medical_qa.config import MILVUS_CONFIG
from contexts.medical_qa.infrastructure.vectorstore import (
    MilvusVectorStore,
    prepare_documents,
)
from contexts.medical_qa.infrastructure.llm import create_llm

SYSTEM_PROMPT = (
    "System: 你是一个非常得力的医学助手，"
    "你可以通过从数据库中检索出的信息找到问题的答案。"
)

USER_PROMPT_TEMPLATE = """User:
利用介于<context>和</context>之间的从数据库中检索出的信息来回答问题，具体的问题介于<question>和</question>之间。
如果提供的信息为空，直接告诉用户当前问题没有再知识库中检索到，不知道的时候坦诚的承认不了解，不要编造不真实的信息。

<context>
{context}
</context>

<question>
{query}
</question>
"""


def format_docs(docs) -> str:
    """把召回到的 Document 列表拼接成一段上下文文本。"""
    return "\n\n".join(doc.page_content for doc in docs)


class RAGAgent:
    """RAG 召回 + DeepSeek 生成的问答机器人。"""

    def __init__(self):
        self.llm = create_llm()
        self.store = MilvusVectorStore()

        # 已存在向量库则加载，否则从 PDF 文献构建
        if os.path.exists(MILVUS_CONFIG["uri"]):
            print("加载已存在的向量库 ......")
            self.store.load()
        else:
            print("未检测到向量库，正在从 PDF 文献构建索引（首次运行较慢）......")
            docs = prepare_documents()
            print(f"共 {len(docs)} 条文献切片")
            self.store.create(docs, drop_old=True)
        # 创建了一个链
        self.chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", SYSTEM_PROMPT),
                    ("human", USER_PROMPT_TEMPLATE),
                ]
            )
            | self.llm
            | StrOutputParser()  # 对大模型输出的内容格式化
        )

    def recall(self, sentence: str, k: int = 10) -> str:
        """召回：dense 单路检索，返回拼接后的上下文字符串。"""
        docs = self.store.search(sentence, k=k, score_threshold=0.6)
        return format_docs(docs) if docs else ""

    def chat_main(self, sentence: str) -> str:
        # 1. 召回   向量数据库中召回内容 相似度搜索
        context = self.recall(sentence)
        # 2. 生成：检索到的上下文 + 问题交给 DeepSeek
        return self.chain.invoke({"context": context, "query": sentence})
