# -*- coding: utf-8 -*-
"""
NL2Cypher 核心：用大模型把自然语言转成 Cypher，并做「生成 -> 校验 -> 执行 -> 格式化」全流程。
领域规则的编排
这是对第一代「规则拼 Cypher」（question_parser_v2.sql_transfer）的换代：
- 旧：根据 question_type 用 if/elif 硬编码拼 Cypher，脆弱、难扩展
- 新：把自然语言 + 图谱 schema 交给 LLM 生成 Cypher，再用规则 + EXPLAIN 校验
"""

from typing import Any, Dict, List, Tuple
from contexts.medical_qa.domain.graph.prompts import (
    create_system_prompt,
    create_user_prompt,
)
from contexts.medical_qa.domain.graph.schemas import MEDICAL_GRAPH_SCHEMA, format_schema
from contexts.medical_qa.domain.graph.validators import CypherValidator
from contexts.medical_qa.domain.ports import GraphStore, LLM


def _strip_code_fence(text: str) -> str:
    """清理 LLM 可能输出的 markdown 代码块包裹。"""
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("cypher"):
            t = t[6:]
        t = t.strip()
    return t


def format_results(results: List[Dict[str, Any]], limit: int = 10) -> str:
    """把 Neo4j 原始记录格式化成一段可读文本（通用，不依赖具体别名）。"""
    if not results:
        return ""

    values: List[str] = []
    for record in results:
        for v in record.values():
            if isinstance(v, str) and v.strip():
                values.append(v.strip())
            elif isinstance(v, (list, tuple)):
                values.extend(x.strip() for x in v if isinstance(x, str) and x.strip())

    # 去重并保持顺序
    seen = set()
    uniq = []
    for v in values:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return "；".join(uniq[:limit])


# 领域层不依赖基础设施层，通过依赖倒置
class NL2Cypher:
    # def __init__(self, llm: LLM, graph: GraphStore):
    # 会自动注入 LLM子类实例，  还会注入 GraphStore的子类实例
    def __init__(self, llm: LLM, graph: GraphStore):
        self.llm = llm
        self.graph = graph

        # 校验器：规则校验 + EXPLAIN 校验（EXPLAIN 走图存储端口）
        self.validator = CypherValidator(self.graph)

    def generate_cypher(self, natural_language: str) -> str:
        """LLM 生成 Cypher 查询。"""
        system_prompt = create_system_prompt(format_schema(MEDICAL_GRAPH_SCHEMA))
        # 调用大模型
        raw = self.llm.complete(
            system_prompt,
            create_user_prompt(natural_language),
            temperature=0.1,
            max_tokens=2048,
        )
        return _strip_code_fence(raw)

    def validate(self, cypher_query: str) -> Tuple[bool, List[str]]:
        return self.validator.validate(cypher_query, MEDICAL_GRAPH_SCHEMA)

    def execute(self, cypher_query: str) -> List[Dict[str, Any]]:
        return self.graph.query(cypher_query)

    def answer(self, natural_language: str) -> Dict[str, Any]:
        """完整 NL2Cypher 流程：生成 -> 校验 -> 执行 -> 格式化。"""
        # 生成Cypher
        cypher = self.generate_cypher(natural_language)
        # 校验
        is_valid, errors = self.validate(cypher)

        results: List[Dict[str, Any]] = []
        if is_valid:
            try:
                # 执行   使用生成的 cypher  去查询内容
                results = self.execute(cypher)
            except Exception as e:
                errors.append(f"执行失败: {e}")
                is_valid = False

        return {
            "cypher": cypher,
            "validated": is_valid,
            "errors": errors,
            "results": results,
            # 格式化
            "answer": format_results(results),
        }

    def close(self):
        self.graph.close()
