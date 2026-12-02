# -*- coding: utf-8 -*-
"""基础设施层：图数据库适配器（Neo4j），实现领域层的 GraphStore 端口。"""

from typing import Any, Dict, List

from neo4j import GraphDatabase

from contexts.medical_qa.config import NEO4J_CONFIG
from contexts.medical_qa.domain.ports import GraphStore


class Neo4jGraph(GraphStore):
    """GraphStore 端口适配器：封装 Neo4j Driver。"""

    def __init__(self, config=None):
        self._driver = GraphDatabase.driver(
            **(config if config is not None else NEO4J_CONFIG)
        )

    def query(self, cypher: str) -> List[Dict[str, Any]]:
        with self._driver.session() as session:
            return session.run(cypher).data()

    # 被 run 的是整条字符串 "EXPLAIN MATCH ... RETURN ..."。
    # Neo4j 服务端收到后，识别出前缀是 EXPLAIN，于是只规划、不执行原查询。
    # 所以：run 执行了，但执行的内容是“生成执行计划”，不是“跑原查询”。
    def explain(self, cypher: str) -> None:
        with self._driver.session() as session:
            session.run(f"EXPLAIN {cypher}")

    def close(self) -> None:
        if self._driver:
            self._driver.close()
