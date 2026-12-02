# -*- coding: utf-8 -*-
"""
知识图谱 schema 定义。

约束 LLM 只能生成符合实际图谱结构的 Cypher：
节点/关系类型必须来自下面这份 schema，不能凭空捏造。

schema 与 build_medicalgraph_v2.py 的实际建图结果保持一致。
"""
from typing import Dict, List

from pydantic import BaseModel


class NodeSchema(BaseModel):
    label: str
    properties: Dict[str, str]  # 属性名 -> 类型


class RelationshipSchema(BaseModel):
    type: str
    from_node: str
    to_node: str
    properties: Dict[str, str]


class GraphSchema(BaseModel):
    nodes: List[NodeSchema]
    relationships: List[RelationshipSchema]


# 实际建图结果（见 contexts/medical_qa/infrastructure/build_graph.py）：
# 7 类节点 + 10 类关系
MEDICAL_GRAPH_SCHEMA = GraphSchema(
    nodes=[
        NodeSchema(
            label="Disease",
            properties={
                "name": "string",
                "desc": "string",
                "prevent": "string",
                "cause": "string",
                "easy_get": "string",
                "cure_lasttime": "string",
                "cure_department": "string",
                "cure_way": "string",
                "cure_prob": "string",
            },
        ),
        NodeSchema(label="Drug", properties={"name": "string"}),
        NodeSchema(label="Food", properties={"name": "string"}),
        NodeSchema(label="Symptom", properties={"name": "string"}),
        NodeSchema(label="Check", properties={"name": "string"}),
        NodeSchema(label="Department", properties={"name": "string"}),
        NodeSchema(label="Producer", properties={"name": "string"}),
    ],
    relationships=[
        RelationshipSchema(type="has_symptom", from_node="Disease", to_node="Symptom", properties={}),
        RelationshipSchema(type="acompany_with", from_node="Disease", to_node="Disease", properties={}),
        RelationshipSchema(type="recommand_drug", from_node="Disease", to_node="Drug", properties={}),
        RelationshipSchema(type="command_drug", from_node="Disease", to_node="Drug", properties={}),
        RelationshipSchema(type="recommand_eat", from_node="Disease", to_node="Food", properties={}),
        RelationshipSchema(type="do_eat", from_node="Disease", to_node="Food", properties={}),
        RelationshipSchema(type="no_eat", from_node="Disease", to_node="Food", properties={}),
        RelationshipSchema(type="need_check", from_node="Disease", to_node="Check", properties={}),
        RelationshipSchema(type="belongs_to", from_node="Disease", to_node="Department", properties={}),
        RelationshipSchema(type="drugs_of", from_node="Drug", to_node="Producer", properties={}),
    ],
)


def format_schema(schema: GraphSchema) -> str:
    """把 schema 渲染成给 LLM 看的可读文本。"""
    lines = ["# 节点类型（label: 属性列表）"]
    for node in schema.nodes:
        props = ", ".join(node.properties.keys())
        lines.append(f"- {node.label}: {props}")

    lines.append("")
    lines.append("# 关系类型（起点 -[类型]-> 终点）")
    for rel in schema.relationships:
        lines.append(f"- {rel.from_node} -[{rel.type}]-> {rel.to_node}")
    return "\n".join(lines)
