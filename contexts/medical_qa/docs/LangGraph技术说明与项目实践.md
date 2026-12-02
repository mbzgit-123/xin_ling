# LangGraph 技术说明与项目实践
    > 项目：杏林医疗 AI 问答系统
    > 落地对象：`--mode agent` 对应的 `ToolCallingAgent`（`application/tool_agent.py`）
    > 定位：本文以 **LangGraph 框架本身**为主角，讲清「它是什么、核心概念、怎么用、本项目用了哪些、还能怎么演进」。
    > 与已有文档互补：
    > - 《ReAct-Agent原理与流程详解.md》—— 讲 ReAct **范式**与执行流程；
    > - 《多跳查询-ReAct工具调用技术分析.md》—— 讲**设计决策与取舍**；
    > - 本文 —— 讲 **LangGraph 框架**的原理与用法，把 `create_agent` 这个"黑盒"拆开。

---

## 目录

- [0. 摘要](#0-摘要)
- [1. LangGraph 是什么](#1-langgraph-是什么)
- [2. 为什么需要 LangGraph：LCEL 的局限](#2-为什么需要-langgraphlcel-的局限)
- [3. 核心概念：State / Node / Edge / 循环](#3-核心概念state--node--edge--循环)
- [4. `create_agent` 的内部图结构](#4-create_agent-的内部图结构)
- [5. 本项目落地：`tool_agent.py` 逐段对应](#5-本项目落地tool_agentpy-逐段对应)
- [6. 多跳是如何发生的：`add_messages` reducer](#6-多跳是如何发生的add_messages-reducer)
- [7. 从 prebuilt 到自定义 `StateGraph`](#7-从-prebuilt-到自定义-stategraph)
- [8. LangGraph 还能做什么：本项目可演进方向](#8-langgraph-还能做什么本项目可演进方向)
- [9. 与已有文档的关系](#9-与已有文档的关系)
- [附录：相关文件清单](#附录相关文件清单)

---

## 0. 摘要
LangGraph 是一个**用「图」来编排 LLM 工作流**的框架。它的核心价值只有一句话：**给 LLM 应用补上「状态」和「循环」两个能力**。
本项目的 `ToolCallingAgent` 用到的只是 LangGraph 的一个预制件 `create_agent`，底层是一张「两个节点 + 一条条件边」的**循环状态机**：

```
用户问题 ──► [agent 节点：LLM 决策] ──(有 tool_calls)──► [tools 节点：执行工具] ──► 回到 agent
                    │
                    └──(无 tool_calls，答完了)──► 最终答案
```

一次 `invoke` 里，这张图会循环多次，每一轮都基于「累积下来的全部历史消息」继续推理——这正是多跳查询能成立的机制。

---

## 1. LangGraph 是什么

**一句话**：LangGraph 是 LangChain 生态里，用来**把 LLM 应用建模成「图」**的库。图里的节点是计算步骤（比如"调一次 LLM""执行一个工具"），边是控制流（"下一步去哪个节点"）。

它解决的不是"怎么让 LLM 更聪明"，而是**"怎么组织多个 LLM/工具步骤之间的流程"**——尤其是那些**不是一条直线走到底**的流程。

三个关键词：

| 关键词 | 含义 | 本项目对应 |
|--------|------|-----------|
| **状态（State）** | 图运行过程中共享、累积的数据 | `messages` 消息列表 |
| **循环（Cycles）** | 图可以有环，节点能反复执行 | ReAct 的"思考→行动→观察"循环 |
| **可控制（Control）** | 每步走哪条边由函数/条件决定 | "有没有 tool_calls"决定继续还是结束 |

LangGraph 可以**独立于 LangChain 使用**（只要你的模型/工具是普通 Python 对象即可），但在本项目里它配合 LangChain 的消息对象（`HumanMessage`/`AIMessage`/`ToolMessage`）一起工作。

---

## 2. 为什么需要 LangGraph：LCEL 的局限

LangChain 早先的编排方式是 **LCEL（LangChain Expression Language）**，用 `|` 管道把组件串起来。本项目里就有它的影子：

```python
# rag_agent.py / hybrid_agent.py 里的用法
self.chain = (
    ChatPromptTemplate.from_messages([...])
    | self.llm
    | StrOutputParser()
)
```

LCEL 本质是一张 **DAG（有向无环图）**——数据从入口流到出口，**只能往前走，不能回头**。这对"检索→拼接→生成"这种**一次成型**的流水线够用（所以 `RAGAgent`、`HybridAgent` 用 LCEL 就很好）。

但它**表达不了循环**。而 Agent 的本质恰恰是循环：

```
问一句 → 想一下 → 调工具 → 看结果 → 不够？再想 → 再调 → ... → 够了 → 答
```

这条流程里，"看结果后回到再想"是一个**环**，LCEL 的 DAG 画不出来。于是要么像旧流水线 `fallback/*` 那样把循环**写死成 if/else**（脆弱、不可扩展），要么引入一个能表达环的编排器——这就是 LangGraph。

> 一句话对比：**LCEL 适合"固定流水线"，LangGraph 适合"需要循环/分叉/回溯的 Agent 流程"**。本项目的三代演进正好对应：`fallback/*`（写死 if/else）→ `HybridAgent`（LCEL 固定流水线）→ `ToolCallingAgent`（LangGraph 循环状态机）。

---

## 3. 核心概念：State / Node / Edge / 循环

LangGraph 的编程模型只有四个概念，掌握这四个就能看懂任何 LangGraph 应用。

### 3.1 State（状态）

状态是一张图运行时的"共享黑板"，所有节点都能读、都能写。它用一个 `TypedDict` 定义，字段可以是普通类型，也可以带 **reducer（合并规则）**。

```python
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```

关键点是那个 `add_messages`：它规定了当多个节点都往 `messages` 里写东西时，**是"追加"而不是"覆盖"**。这是后面多跳能成立的根（见 §6）。

### 3.2 Node（节点）

节点就是一个普通 Python 函数：**输入当前状态，返回一个"部分更新"**，LangGraph 会把这份更新按 reducer 合并回状态。

```python
def call_model(state: State):
    response = llm_with_tools.invoke(state["messages"])  # 读状态
    return {"messages": [response]}                      # 返回部分更新（会追加）
```

### 3.3 Edge（边）

边决定"这个节点跑完后去哪"。有两种：

| 类型 | 写法 | 语义 |
|------|------|------|
| **普通边** | `add_edge("A", "B")` | 固定：A 结束一定去 B |
| **条件边** | `add_conditional_edges("A", router, {...})` | 动态：A 结束后调 `router` 函数，按返回值路由 |

条件边是 Agent 的"大脑分叉点"——它让"下一步去哪"变成**运行时由状态决定**，而不是写死在代码里。

### 3.4 循环

普通边可以连出环（`A → B → A`），这就是循环。为了防止死循环，LangGraph 内置了 **`recursion_limit`（默认 25）**——图里节点执行超过这个次数就抛异常中断。这正是本项目 ReAct 收敛性的兜底（见 §8.1）。

---

## 4. `create_agent` 的内部图结构

本项目没有手写 `StateGraph`，而是用了预制件（`tool_agent.py:16`）：

```python
from langchain.agents import create_agent
```

`create_agent(llm, tools, system_prompt=...)` 在内部**自动生成一张标准 ReAct 图**，等价于两个节点 + 一条条件边：

```
                ┌────────────────────────────────────────┐
   START ──────►│           agent 节点                    │
                │   response = llm.bind_tools(tools)      │
                │            .invoke(state["messages"])   │
                │   return {"messages": [response]}       │
                └───────────────┬────────────────────────┘
                                │ 看最后一条消息
                    有没有 tool_calls？
                   ┌────────────┴────────────┐
                有                         无（答完了）
                   ▼                          ▼
        ┌─────────────────┐                 END
        │   tools 节点     │
        │  ToolNode(tools) │──► 执行工具，回填 ToolMessage
        │  return {...}    │         │
        └─────────────────┘         │
                 ▲                  │
                 └──────────────────┘（无条件回到 agent）
```

两个节点：

- **agent 节点**：调用 `model.bind_tools(tools).invoke(messages)`。产出的 `AIMessage` 可能带 `tool_calls`（"我要调工具"），也可能不带（"我答完了"）。
- **tools 节点**：`ToolNode` 真正执行工具，把结果写成 `ToolMessage` 追加回 `messages`。

一条条件边（agent → tools 或 END）+ 一条普通边（tools → agent）构成循环，直到某轮 `AIMessage` 不再带 `tool_calls`，走 END 结束。

> 注：上述「两个节点 + 一条条件边」是 `create_agent` 底层 ReAct 循环的**概念模型**；LangChain 1.x 的 `create_agent` 内部通过 middleware 组装、仍编译成 LangGraph 的 `CompiledStateGraph`，对外行为等价。本项目只消费了它的对外接口（`tool_agent.py:55-57`），未改写其内部图。§7 会展示如何用 `StateGraph` 手写一张等价的图。

---

## 5. 本项目落地：`tool_agent.py` 逐段对应

LangGraph 在本项目里的全部使用，浓缩在 `application/tool_agent.py` 的三处。

### 5.1 构建（`tool_agent.py:52-57`）

```python
# 较低温度，减少乱调工具的幻觉；create_agent 内部会自动绑定工具
self.llm = create_llm(temperature=0.2)
self.agent = create_agent(
    self.llm, build_tools(self.store, self.nl2cypher), system_prompt=SYSTEM_PROMPT
)
```

三件原料：

| 原料 | 作用 | 来源 |
|------|------|------|
| `llm`（温度 0.2） | 决策用的 LLM，低温保证"调哪个工具"稳定 | `create_llm(temperature=0.2)` |
| `tools`（2 个） | `search_documents`（文献）、`query_knowledge_graph`（图谱） | `build_tools(store, nl2cypher)` |
| `system_prompt` | 系统提示词，约束"严谨、有依据、不编造" | `SYSTEM_PROMPT` |

`create_agent` 会自动把两个工具的 name + JSON Schema 注入 API 请求，使 LLM 有能力输出结构化的 `tool_calls`（底层由 middleware 组装，等价于旧版 `create_react_agent` 里的 `bind_tools`）。

### 5.2 调用（`tool_agent.py:89-91`）

```python
result = self.agent.invoke({"messages": [("user", sentence)]})
messages = result["messages"]
answer = messages[-1].content if messages else ""
```

一次 `invoke` 在内部展开成多轮「agent → tools → agent → …」，直到 LLM 输出**不带 `tool_calls` 的 AIMessage**。返回的 `result["messages"]` 是**完整累积的历史**，最后一条就是最终答案。

### 5.3 护栏取证（`tool_agent.py:64-70`）

```python
def _collect_tool_context(self, messages: List) -> str:
    parts = []
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.content:
            parts.append(msg.content)
    return "\n\n".join(parts)
```

这一步巧妙地利用了 LangGraph 的**状态累积特性**：多跳过程中每一跳的工具返回都以 `ToolMessage` 形式留在 `messages` 里，把它们全拼起来，就是事实护栏核查"答案有没有依据"的完整证据链。

---

## 6. 多跳是如何发生的：`add_messages` reducer

多跳查询（"感冒吃什么药？这些药哪个厂家生产？"）之所以能在一次 `invoke` 里自动完成，机制根子在 §3.1 的 `add_messages`。

关键点：**agent 节点每次 `return {"messages": [response]}`，都是"追加"而不是"替换"**。于是：

```
第 1 轮：messages = [HumanMessage(问题)]
         agent 节点 → 追加 AIMessage(tool_calls=[query_knowledge_graph("感冒推荐药品")])
         tools 节点 → 追加 ToolMessage("对乙酰氨基酚、布洛芬、...")
第 2 轮：messages = [HumanMessage, AIMessage(tool_calls), ToolMessage(药名), ...]
         agent 节点读到的不是"光秃秃的问题"，而是"问题 + 上一跳的完整结果"
         → 于是它发现"还没查到厂家"，发起第二跳
         → 追加 ToolMessage("对乙酰氨基酚→XX药业、布洛芬→YY药业、...")
第 3 轮：messages 里已有全部中间结果，LLM 认为够了 → 追加 AIMessage(最终答案，无 tool_calls)
```

用表格看状态流转：

| 轮次 | 触发 | 追加到 messages 的内容 | LLM 读到的关键信息 |
|------|------|----------------------|------------------|
| 0 | 入口 | `HumanMessage("感冒吃什么药？这些药哪个厂家生产？")` | 只有问题 |
| 1a | agent | `AIMessage(tool_calls=[query_knowledge_graph])` | — |
| 1b | tools | `ToolMessage("对乙酰氨基酚、布洛芬…")` | 药名 |
| 2a | agent | `AIMessage(tool_calls=[query_knowledge_graph("…生产厂家")])` | 药名，缺厂家 |
| 2b | tools | `ToolMessage("对乙酰氨基酚→XX药业…")` | 厂家 |
| 3 | agent | `AIMessage(最终答案)`（无 tool_calls）→ END | 信息齐全 |

**一句话总结**：`add_messages` reducer 让"每一步的观察"都累积进状态，下一轮 LLM 看得到全部历史——这就是 LangGraph 用「状态累积」替代 LCEL 的「单向流水」后，多跳自然成立的原因。

---

## 7. 从 prebuilt 到自定义 `StateGraph`

`create_agent` 是"开箱即用"，但它内部就是一张 `StateGraph`。把它**手写出来**，能看清 LangGraph 的完整编程范式，也为后续定制（加节点、改路由、加预算）打基础。

下面是与本项目 `create_agent` **等价**的自定义实现：

```python
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from contexts.medical_qa.application.tools import build_tools
from contexts.medical_qa.infrastructure.llm import create_llm


# 1) 定义状态：messages 用 add_messages 追加合并
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# 2) 绑定工具后的 LLM（手动 bind_tools，等价 create_agent 内部的工具注入）
llm_with_tools = create_llm(temperature=0.2).bind_tools(build_tools(store, nl2cypher))


# 3) agent 节点：读状态 → 调 LLM → 返回追加的消息
def call_model(state: State):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# 4) 路由函数：看最后一条消息有没有 tool_calls
def should_continue(state: State):
    last = state["messages"][-1]
    return "tools" if last.tool_calls else END


# 5) 组装图
builder = StateGraph(State)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(build_tools(store, nl2cypher)))
builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent", should_continue, {"tools": "tools", END: END}
)
builder.add_edge("tools", "agent")
graph = builder.compile()

# 6) 调用方式与 prebuilt 完全一致
result = graph.invoke({"messages": [("user", sentence)]})
answer = result["messages"][-1].content
```

对照 §4 的图，逐行都能对上：

| 代码 | 对应图结构 |
|------|-----------|
| `add_node("agent", call_model)` | agent 节点 |
| `add_node("tools", ToolNode(...))` | tools 节点 |
| `add_edge(START, "agent")` | 入口边 |
| `add_conditional_edges("agent", should_continue, ...)` | 条件边（有 tool_calls 去 tools，否则 END） |
| `add_edge("tools", "agent")` | 普通边（循环回 agent） |
| `compile()` | 把图编译成可 `invoke` 的执行器 |

**为什么项目用 prebuilt 而不是手写**：当前场景就是标准的 ReAct，`create_agent` 已经封装好了，没必要重造轮子。但一旦要加"最大步数预算""检索结果后置处理""多路召回并行"等定制逻辑，就需要回到这张手写图上来改。

---

## 8. LangGraph 还能做什么：本项目可演进方向

本项目只用了 LangGraph 的"冰山一角"（一个 prebuilt ReAct）。以下能力 LangGraph 原生支持，可作为演进方向（均为分析，未改动代码）。

### 8.1 步数/预算控制（`recursion_limit`）

`create_agent` 默认 `recursion_limit` 较高，极端情况下 LLM 可能循环调用同一工具不收敛。可在 `invoke` 时收紧：

```python
graph.invoke({"messages": [("user", sentence)]}, config={"recursion_limit": 10})
```

### 8.2 会话记忆与时间旅行（Checkpointer）

给图挂一个 `checkpointer`，就能按 `thread_id` 保存每个会话的状态，支持多轮对话记忆、甚至回退到历史某一步：

```python
from langgraph.checkpoint.memory import MemorySaver

graph = builder.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "user-123"}}
graph.invoke({"messages": [("user", sentence)]}, config=config)
```

### 8.3 流式输出（Streaming）

`invoke` 是一次性拿结果，`stream` 能逐步吐出 token 或中间节点，适合 Web 端打字机效果（`web.py` 目前是同步一次返回）：

```python
for chunk in graph.stream({"messages": [("user", sentence)]}, stream_mode="messages"):
    ...
```

### 8.4 人在回路（Human-in-the-loop）

用 `interrupt` 在关键节点暂停、等待人工确认再继续——对医疗场景"高风险回答需人工复核"是天然的契合点（当前护栏只是追加提醒，不拦截）。

### 8.5 并行 / 多节点编排

LangGraph 支持多节点并行、子图（subgraph）、多 Agent 协作。当前只有「文献检索 + 图谱查询」两个工具串行决策，若未来要"两路召回并行后再融合"，可把图扩成带并行分支的结构。

> 这些方向的价值排序、要不要落地，取决于项目阶段。可结合《多跳查询-ReAct工具调用技术分析.md》§7 的"局限与改进"一起看。

---

## 9. 与已有文档的关系

| 文档 | 主角 | 回答的问题 |
|------|------|-----------|
| 《ReAct-Agent原理与流程详解.md》 | ReAct 范式 | ReAct 怎么想、怎么动、完整流程长什么样 |
| 《多跳查询-ReAct工具调用技术分析.md》 | 设计取舍 | 为什么工具返回字符串、为什么护栏放循环外、为什么温度 0.2 |
| **本文** | **LangGraph 框架** | **LangGraph 是什么、核心概念、怎么用、黑盒里是什么、还能怎么演进** |

三篇合起来，覆盖了"范式（ReAct）→ 框架（LangGraph）→ 落地（杏林）→ 取舍（技术分析）"的完整链条。

---

## 附录：相关文件清单

| 文件 | 角色 | 关键位置 |
|------|------|---------|
| `application/tool_agent.py` | LangGraph ReAct Agent 落地 | `16`（import）、`55-57`（构建）、`64-70`（护栏取证）、`87-95`（invoke） |
| `application/tools.py` | 工具工厂（`build_tools`） | `19-78` |
| `application/hybrid_agent.py` | LCEL 固定流水线（对照组） | `51-61`（LCEL chain） |
| `application/rag_agent.py` | LCEL 单路 RAG（对照组） | `53-62`（LCEL chain） |
| `infrastructure/llm.py` | `create_llm` / `OpenAILlm` | `10-44` |
| `domain/guardrail/fact_guardrail.py` | 事实护栏（循环外） | `45-76` |
