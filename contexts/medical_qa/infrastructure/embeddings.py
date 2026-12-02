# -*- coding: utf-8 -*-
"""RAG 基础设施层：嵌入模型工厂（BGE-M3 本地向量化）。"""

from langchain_huggingface import HuggingFaceEmbeddings
from contexts.medical_qa.config import EMBEDDING_MODEL


def create_embeddings():
    """创建 BGE-M3 嵌入模型（首次运行会自动下载权重）。"""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
