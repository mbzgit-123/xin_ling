# -*- coding: utf-8 -*-
"""基础设施层：对话大模型工厂 + LLM 端口适配器。"""

from langchain_openai import ChatOpenAI
from openai import OpenAI

from contexts.medical_qa.config import NL2CYPHER_LLM_CONFIG, RAG_LLM_CONFIG
from contexts.medical_qa.domain.ports import LLM


def create_llm(temperature: float = 0.7):
    """创建 DeepSeek 对话模型（OpenAI 兼容接口，LangChain Runnable）。

    供应用层 LangChain 链（RAG/hybrid/agent）使用。
    """
    return ChatOpenAI(
        model=RAG_LLM_CONFIG["model"],
        openai_api_key=RAG_LLM_CONFIG["api_key"],
        base_url=RAG_LLM_CONFIG["base_url"],
        temperature=temperature,
        max_tokens=2048,
    )


class OpenAILlm(LLM):
    """LLM 端口适配器：基于 OpenAI 兼容接口（DeepSeek 等），供领域层注入。"""

    def __init__(self, api_key=None, base_url=None, model=None):
        self._client = OpenAI(
            api_key=api_key if api_key is not None else NL2CYPHER_LLM_CONFIG["api_key"],
            base_url=(
                base_url if base_url is not None else NL2CYPHER_LLM_CONFIG["base_url"]
            ),
        )
        self._model = model or NL2CYPHER_LLM_CONFIG["model"]

    # 子类实重写了父类的函数
    # 子类实重写了父类的函数
    # 子类实重写了父类的函数
    def complete(
        self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 2048
    ) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content
