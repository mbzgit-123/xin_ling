# -*- coding: utf-8 -*-
"""
Cypher 校验器。

两层校验：
1. 规则校验（RuleBasedValidator）：无需 Neo4j 连接，检查注入/破坏性操作、语法要点、schema 合法性
2. EXPLAIN 校验（CypherValidator）：连接 Neo4j 跑 EXPLAIN，验证执行计划（不实际执行）
"""
import re
from typing import List, Tuple


class RuleBasedValidator:
    """不依赖 Neo4j 连接的规则校验器（兜底）。"""

    # 破坏性关键字，一律拒绝
    DANGEROUS_PATTERNS = [
        r"\bDROP\b",
        r"\bDELETE\b",
        r"\bDETACH\b",
        r"\bREMOVE\b",
        r"\bSET\b",
        r"\bCREATE\b",
        r"\bMERGE\b",
    ]
    # 合法的读查询开头
    READ_PREFIXES = ("MATCH", "CALL", "RETURN", "OPTIONAL", "UNWIND")

    def validate(self, cypher_query: str, schema) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        q = (cypher_query or "").strip()

        if not q:
            return False, ["Cypher 查询为空"]

        upper = q.upper()

        # 1. 必须以读查询开头
        if not any(upper.startswith(p) for p in self.READ_PREFIXES):
            errors.append("查询必须以 MATCH/CALL/RETURN/OPTIONAL 等读操作开头")

        # 2. 破坏性操作检查（防注入/误删）
        for pattern in self.DANGEROUS_PATTERNS:
            if re.search(pattern, upper):
                keyword = pattern.replace("\\b", "").strip()
                errors.append(f"检测到破坏性关键字: {keyword}")

        # 3. MATCH 查询必须包含 RETURN
        if upper.startswith("MATCH") and "RETURN" not in upper:
            errors.append("MATCH 查询缺少 RETURN 子句")

        # 4. schema 合法性：节点标签、关系类型必须在 schema 内
        valid_labels = {n.label for n in schema.nodes}
        valid_rels = {r.type for r in schema.relationships}
        node_labels = re.findall(r"\([^)]*:([A-Za-z][A-Za-z0-9_]*)", q)
        rel_types = re.findall(r"\[[^\]]*:([A-Za-z][A-Za-z0-9_]*)", q)

        for label in node_labels:
            if label not in valid_labels:
                errors.append(f"未知节点标签: {label}")
        for rel in rel_types:
            if rel not in valid_rels:
                errors.append(f"未知关系类型: {rel}")

        return (len(errors) == 0), errors


class CypherValidator(RuleBasedValidator):
    """基于图存储端口的校验器：规则校验 + EXPLAIN 执行计划校验。"""

    def __init__(self, graph):
        self.graph = graph

    def validate(self, cypher_query: str, schema) -> Tuple[bool, List[str]]:
        ok, errors = super().validate(cypher_query, schema)
        if not ok:
            return ok, errors

        # EXPLAIN 只做语法/计划校验，不实际执行、不产生副作用
        try:
            self.graph.explain(cypher_query)
        except Exception as e:
            errors.append(f"EXPLAIN 校验失败: {e}")
            ok = False

        return ok, errors
