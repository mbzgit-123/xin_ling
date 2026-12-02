# ReAct Agent 原理与流程详解

> 项目：杏林医疗 AI 问答系统
> 分析对象：`--mode agent` 对应的 `ToolCallingAgent`（`application/tool_agent.py`）
> 本文聚焦「原理」与「流程」，与《多跳查询-ReAct工具调用技术分析.md》互补：那份讲「设计决策与取舍」，这份讲「底层机制与执行过程」。


## 目录

- [0. 摘要](#0-摘要)
- [1. ReAct 的底层原理](#1-react-的底层原理)
- [2. `create_agent` 的图结构](#2-create_agent-的图结构)
- [3. 工具绑定机制（bind_tools）](#3-工具绑定机制bind_tools)
- [4. 完整流程逐步拆解](#4-完整流程逐步拆解)
- [5. message 状态机详解](#5-message-状态机详解)
- [6. 本项目的具体实现映射](#6-本项目的具体实现映射)
- [7. 完整流程图](#7-完整流程图)
- [8. 与 hybrid 模式的流程对比](#8-与-hybrid-模式的流程对比)
- [9. RAG 检索修复：硬 top-k 与相关性过滤](#9-rag-检索修复硬-top-k-与相关性过滤)

---

## 0. 摘要

`ToolCallingAgent` 的本质是：**把「先查什么、再查什么、查几次」这个控制权，从程序员写的 if/else 里拿出来，交给 LLM 在运行时实时决策**。

它基于 LangChain 的 `create_agent`（底层编译为 LangGraph 图），底层是一个「两节点 + 条件边」的**循环状态机**：LLM 节点负责「思考并决定调哪个工具」，工具节点负责「真正执行并回填结果」，两者循环往复，直到 LLM 认为信息足够、输出最终答案为止。

一句话概括执行流程：

```
用户问题 → [LLM 决策] ⇄ [工具执行] → 最终答案 → 事实护栏 → 返回
            └──────── 循环（多跳）────────┘
```

---

## 1. ReAct 的底层原理

### 1.1 什么是 ReAct

**ReAct = Reasoning（推理）+ Acting（行动）**，来自 2022 年的论文《ReAct: Synergizing Reasoning and Acting in Language Models》。核心思想是让 LLM 在**同一个循环里**交替做两件事：

1. **Reason**：用自然语言「思考」下一步该做什么、已知哪些信息、还缺什么。
2. **Act**：根据思考结果，调用一个外部工具（搜索、查询数据库、执行代码等）去**获取新信息**。
3. **Observe**：把工具返回的结果纳入上下文，作为下一轮推理的依据。

这个「思考 → 行动 → 观察」的循环，正是**多跳查询**能够成立的根本原因：每一跳的「观察」都喂给下一跳的「思考」。

### 1.2 为什么需要 ReAct（对比三类范式）

| 范式 | 能力 | 缺陷 |
|------|------|------|
| **纯生成**（直接让 LLM 答） | 依赖模型记忆，快 | 会编造（幻觉），无外部依据，知识有截止日期 |
| **纯检索**（固定 RAG 流水线） | 有据可依 | 只会「查一次就答」，做不了多跳，且不管需不需要都查 |
| **ReAct**（LLM 自主调工具） | 按需查、多次查、交叉查 | 多花 LLM 调用，成本高，可能不收敛 |

本项目的三代演进正好对应上表：`fallback/*`（规则）→ `HybridAgent`（固定检索）→ `ToolCallingAgent`（ReAct）。

### 1.3 ReAct 循环的三要素在本项目中的对应

| ReAct 要素 | 本项目对应 |
|-----------|-----------|
| Reason | LLM 生成 AIMessage，决定调不调工具、调哪个、传什么参数 |
| Act | 执行 `search_documents` 或 `query_knowledge_graph` |
| Observe | 工具返回的可读字符串作为 ToolMessage 回填进 `messages` |

---

## 2. `create_agent` 的图结构

> 以下描述基于 LangChain `create_agent`（底层编译为 LangGraph 的 `CompiledStateGraph`）的实现，并结合本项目 `tool_agent.py:55-57` 的调用证据。标准行为标注为「框架行为」，代码确证标注为「代码确证」。

### 2.1 两个核心节点

`create_agent(llm, tools, system_prompt=...)` 在内部构建了一个 `StateGraph`（`CompiledStateGraph`），包含两个节点：

```
┌────────────────────┐         ┌────────────────────┐
│     agent 节点      │         │     tools 节点      │
│  (LLM 决策 + 生成)  │ ──────► │  (执行工具调用)      │
└────────────────────┘         └────────────────────┘
         ▲                              │
         └──────────── 回填结果 ─────────┘
```

- **agent 节点**（框架行为）：接收当前 `messages` 状态，调用 `model.bind_tools(tools).invoke(messages)`，产出一个 `AIMessage`。这个 `AIMessage` 可能带 `tool_calls`（表示「我要调工具」），也可能不带（表示「我答完了」）。
- **tools 节点**（框架行为）：检查最后一个 `AIMessage` 的 `tool_calls`，逐一执行对应工具，把每个结果封装成 `ToolMessage` 返回。

### 2.2 状态：messages 的累积机制

状态只有一个字段：`messages`，且使用 LangGraph 的 **`add_messages` reducer** 做累积（框架行为）。这意味着每次节点返回的新消息，都是**追加**到历史后面，而不是覆盖。这是多跳成立的关键：

- 第 1 跳的工具结果追加进 `messages`；
- LLM 下一轮能看到「用户问题 + 第 1 跳结果」，于是能据此发起第 2 跳。

**代码确证**：`tool_agent.py:89` 用 `self.agent.invoke({"messages": [("user", sentence)]})` 初始化状态，`result["messages"]` 返回的就是累积后的完整消息列表。

### 2.3 循环控制：条件边

两个节点之间是一条**条件边**（框架行为），判断逻辑：

```
从 agent 节点出发：
  如果最后一个 AIMessage 含 tool_calls → 进入 tools 节点
  否则 → END（循环结束，输出最终答案）

从 tools 节点出发：
  无条件回到 agent 节点
```

于是形成「agent → tools → agent → tools → …」的循环，直到 LLM 输出一个**不带 tool_calls 的 AIMessage** 为止。

---

## 3. 工具绑定机制（bind_tools）

### 3.1 `@tool` 装饰器做了什么

`tools.py` 里的 `@tool`（来自 `langchain_core.tools`）把普通 Python 函数变成一个「带 schema 描述」的工具对象。它提取三样东西（框架行为）：

1. **函数签名**（参数名、类型、默认值）→ 转成 JSON Schema；
2. **docstring** → 转成工具的 `description`；
3. **函数体** → 作为工具真正执行时调用的逻辑。

### 3.2 bind_tools 把工具变成 LLM 的「函数调用」

`create_agent` 内部会自动把工具绑定进请求（**代码确证**：`tool_agent.py:52` 注释明确写了「create_agent 内部会自动绑定工具」，旧版 `create_react_agent` 里对应 `bind_tools`）。工具绑定会把工具的 name + JSON Schema 塞进 API 请求的 `tools` 字段，这样 LLM 在生成时就有能力输出结构化的 `tool_calls`，而不是只能输出纯文本。

### 3.3 docstring 是「路由说明书」

工具能不能被「正确地」调用，很大程度上取决于 docstring 写得好不好。看本项目的两个 docstring：

- `search_documents`（`tools.py:26-31`）：**「适合回答需要医学文献依据的问题（如疾病表现、诊治、预防等）」**——这是在告诉 LLM：偏「医学知识/文献」的问题找我。
- `query_knowledge_graph`（`tools.py:47-51`）：**「适合回答需要精确关系 / 多跳推理的问题」**——这是在告诉 LLM：偏「结构化关系」的问题找我。

LLM 就是靠这两段描述做「路由」：看到问题后判断它更像哪一类，从而决定调哪个工具。

### 3.4 路由决策：什么时候走 RAG、走图谱、还是都走

先说结论：**「走哪条路」不是代码里写死的 if/else，而是 LLM 读工具说明后做的「软路由」**。代码只给了 LLM 三个提示信号（两个 docstring + `SYSTEM_PROMPT` + 温度 0.2），LLM 拿到问题后对照 docstring 做语义判断：**这个问题的答案更像「一条精确的结构化关系」，还是更像「一段需要文献佐证的医学知识」？**

判断的大前提是两种数据源的**能力边界**：

| | 知识图谱（Neo4j） | RAG 文献（Milvus） |
|---|---|---|
| 数据形态 | 点 + 边（结构化） | PDF 段落（非结构化） |
| 擅长 | 精确关系、多跳、反查 | 开放式科普、大段解释 |
| 覆盖范围 | 窄（仅 7 节点 10 关系） | 广（整本医学文献） |
| 典型问题 | 「感冒吃什么药」 | 「长期熬夜有什么危害」 |

基于这个边界，路由在实践中有三种表现：

**情况 A：只走知识图谱** —— 问题能精确映射到「实体 + 关系」，且这条关系在 schema 白名单内。

- 例：「感冒会出现哪些症状？」
- 「感冒」是 `Disease` 节点，「症状」对应 `has_symptom` 边 → schema 里有这条边
- LLM 判断：这是「精确关系」问题 → 调 `query_knowledge_graph`
- 为什么不走 RAG？一条 Cypher 就能精确答出「发热、咳嗽、流涕…」，文献反而啰嗦且不保证命中

**情况 B：只走 RAG** —— 开放式科普，没有明确的结构化关系。

- 例：「长期熬夜对心血管健康有哪些影响？」
- 「熬夜」不是 schema 里的节点，也没有「熬夜→心血管」这条边
- LLM 判断：这是「需要医学文献依据」的开放式问题 → 调 `search_documents`
- 为什么不走图谱？图谱里根本没有这条关系，查了也是「无结果」

**情况 C：两者都走（多跳）** —— 先结构化查，再开放式补充。这是最能体现「自主决策 + 多跳」的情况。

主例：「**糖尿病的并发症有哪些？这些并发症平时该怎么护理？**」

这个问题天然拆成两步，第二步依赖第一步的结果：

```
第 1 跳：走图谱
  LLM 判断「糖尿病→并发症」是精确关系（acompany_with 边）
  → 调 query_knowledge_graph("糖尿病并发症")
  → 返回「糖尿病足、糖尿病肾病、视网膜病变、…」

第 2 跳：走 RAG
  LLM 拿到并发症名单后，发现「怎么护理」是开放式科普，图谱里没有这条边
  → 调 search_documents("糖尿病并发症 护理")
  → 返回文献里关于护理的段落

第 3 步：综合两路，生成最终答案
```

完整 message 流转：

| 轮次 | 消息类型 | 内容 |
|------|---------|------|
| 0 | HumanMessage | 糖尿病的并发症有哪些？这些并发症平时该怎么护理？ |
| 1 | AIMessage(tool_calls) | 调 `query_knowledge_graph("糖尿病并发症")` |
| 2 | ToolMessage | 糖尿病足、糖尿病肾病、视网膜病变… |
| 3 | AIMessage(tool_calls) | 调 `search_documents("糖尿病并发症 护理")` |
| 4 | ToolMessage | 【来源: 糖尿病护理.pdf 第12页】… |
| 5 | AIMessage | 综合并发症名单 + 护理要点，生成最终答案 |

**注意第 3 步的决策**：LLM 是**看到第 2 步返回的并发症名单之后**，才决定「这些并发症的护理需要去查文献」。这就是多跳的本质——第二跳的工具选择是**由第一跳的结果驱动的**，而不是一开始就计划好的。

**软路由 vs 硬规则**：第一代 `fallback/question_classifier_v2.py` 里，走哪条路是**硬编码**的——用词典 + 一大串 if/elif 判断 `question_type`（`classify` 方法里有十几条 `if question_type == "disease_symptom"` 之类的分支）。而 `--mode agent` 里**没有任何一条 if/else 在决定「走 RAG 还是走图谱」**，这个决策完全交给了 LLM：

- 优点：灵活，能处理没见过的问法、能多跳、能交叉
- 代价：**不确定**——LLM 可能判断错（该查图谱时去查了文献）。这正是温度设 0.2、以及 docstring 要写得足够清楚的原因

### 3.5 两者都走有两种形态：并行 vs 串行

「情况 C」里的「两者都走」还能再细分。因为 LLM 在一个 `AIMessage` 里**可以产出多个 `tool_calls`**（这是 `bind_tools` 的能力），所以「两个工具都调」有两种实现方式：

**① 同轮并行（parallel tool calls）** —— 一个 `AIMessage` 同时发两个调用：

```
AIMessage(tool_calls=[
  search_documents("感冒的预防与治疗文献"),
  query_knowledge_graph("感冒推荐药物"),
])
→ [ToolMessage(文献片段), ToolMessage(图谱事实)] 一起回填
```

**② 跨轮串行（多跳）** —— 先调一个，看到结果后再调另一个（即 3.4「情况 C」的走法）：

```
AIMessage(tool_calls=[query_knowledge_graph("感冒推荐药品")])
→ ToolMessage("对乙酰氨基酚、布洛芬…")
→ AIMessage(tool_calls=[search_documents("对乙酰氨基酚 文献依据")])  ← 参数来自上一跳
→ ToolMessage(...)
```

两者区别：

| | 并行 | 串行 |
|---|---|---|
| 依赖关系 | 两路无依赖，参数独立 | 第二跳依赖第一跳结果 |
| 触发条件 | 问题同时需要两类证据，且无需接力 | 第二步的查询词由第一步结果决定 |
| 典型问题 | 「感冒吃什么药？有循证依据吗」 | 「糖尿病的并发症怎么护理」（3.4 例） |

**什么时候 LLM 会「两个都调」？** 三个信号：

1. 问题**同时需要**「精确关系」+「文献依据」；
2. LLM 对单一来源不放心，想交叉验证；
3. 反过来说，`temperature=0.2` + `SYSTEM_PROMPT`（"优先依据工具返回"）会抑制「无脑都查」——纯问候或单源可答时，通常只调一个或都不调。

**一个待改进项（非 bug）**：默认 `create_agent` 允许并行 tool_calls。若想强制「一次只准调一个」（避免两路召回互相干扰），需要额外配置，本项目目前没做这个限制。

---

## 4. 完整流程逐步拆解

### 4.1 初始化阶段（`tool_agent.py:36-62`）

`__init__` 做的事，按顺序：

1. **初始化 Milvus 向量库**（`37-46`）：复用 `RAGAgent` 的加载逻辑——已存在则 `load()`，否则从 PDF 构建索引。这一步与 RAG 模式共用，只是这里不直接调，而是包成工具。
2. **初始化 NL2Cypher**（`48-49`）：`NL2Cypher(llm=OpenAILlm(), graph=Neo4jGraph())`，内部会持有 Neo4j driver 和一个用于生成 Cypher 的 LLM。
3. **构建 ReAct Agent**（`52-57`）：`create_llm(temperature=0.2)` + `build_tools(...)` + `SYSTEM_PROMPT`，三者交给 `create_agent`。
4. **初始化事实护栏**（`59-62`）：`FactGuardrail(OpenAILlm())`，独立于 ReAct 循环之外。

### 4.2 一次 `invoke` 的内部循环（`tool_agent.py:87-95`）

`chat_main` 调 `self.agent.invoke({"messages": [("user", sentence)]})`，内部展开为多轮循环。以「感冒吃什么药？这些药哪个厂家生产？」为例：

```
第 1 轮
  agent 节点：LLM 读问题 → 决定调 query_knowledge_graph("感冒推荐药品")
              输出 AIMessage(tool_calls=[{name: "query_knowledge_graph", args: {...}}])
  tools 节点：执行 NL2Cypher.answer() → 生成 Cypher → 校验 → 查 Neo4j
              返回 ToolMessage("对乙酰氨基酚、布洛芬、...")

第 2 轮
  agent 节点：LLM 读到「对乙酰氨基酚、布洛芬」→ 发现还没查到厂家
              决定再调 query_knowledge_graph("对乙酰氨基酚 布洛芬 生产厂家")
              输出 AIMessage(tool_calls=[...])
  tools 节点：再执行一次 → 返回 ToolMessage("对乙酰氨基酚→XX药业、...")

第 3 轮
  agent 节点：LLM 认为信息足够 → 输出不带 tool_calls 的 AIMessage(最终答案)
  → 条件边判定：无 tool_calls → END
```

### 4.3 终止条件

循环在「LLM 输出不带 `tool_calls` 的 AIMessage」时结束。此外框架默认还有 `recursion_limit`（最大步数上限）兜底，防止 LLM 无限调工具。

---

## 5. message 状态机详解

`messages` 列表里的每条消息有明确类型，各司其职：

| 顺序 | 类型 | 谁产生 | 作用 |
|------|------|--------|------|
| 1 | `HumanMessage` | 用户输入 | 问题的起点 |
| 2 | `AIMessage`（带 `tool_calls`） | LLM | 表达「我要调哪个工具、传什么参数」 |
| 3 | `ToolMessage` | 工具执行 | 工具的真实返回结果，回填给 LLM |
| 4 | `AIMessage`（带 `tool_calls`） | LLM | 第二跳决策（可选） |
| 5 | `ToolMessage` | 工具执行 | 第二跳结果（可选） |
| … | … | … | … |
| N | `AIMessage`（不带 `tool_calls`） | LLM | **最终答案**，循环终止 |

两个关键点：

1. **`ToolMessage` 是「观察」，`AIMessage` 是「思考 + 决策」**——ReAct 的 Reason/Act/Observe 就藏在这两种消息的交替里。
2. **最终答案取 `messages[-1]`**（`tool_agent.py:91`）——因为最后一条不带 tool_calls 的 AIMessage 就是 LLM 的最终回答。

**代码确证**：`_collect_tool_context`（`tool_agent.py:64-70`）专门遍历 `messages`，把所有 `ToolMessage` 的 `content` 抽出来拼成护栏的参考上下文——这恰好利用了「多跳全过程的观察都保留在 messages 里」这一特性。

---

## 6. 本项目的具体实现映射

### 6.1 两个工具

| 工具 | 底层 | 关键位置 |
|------|------|---------|
| `search_documents` | Milvus dense 单路（默认）+ 阈值过滤 | `tools.py:28-51` |
| `query_knowledge_graph` | NL2Cypher → Neo4j | `tools.py:47-64` |

### 6.2 图谱工具内部的嵌套 LLM

一个容易被忽略的细节：`query_knowledge_graph` 内部调用的 `NL2Cypher.answer()`（`tools.py:55`）本身还会再用一次 LLM 生成 Cypher（`domain/graph/nl2cypher.py:59-65`，用 `OpenAILlm` 的 `complete`）。

所以一次涉及图谱的问答，**至少发生两次 LLM 调用**：

```
外层 ReAct：LLM 决策「调 query_knowledge_graph」
内层 NL2Cypher：LLM 生成 Cypher
```

这也是 ReAct 相比 hybrid「更贵」的原因之一：hybrid 里 NL2Cypher 是直接串在流水线里的，没有外层那一次决策调用；而 agent 多了一层「决策 LLM」。

### 6.3 schema vs 数据：为什么 LLM 只拿到 10 种关系类型

一个容易产生的理解偏差：「把知识图谱中的所有关系都给大模型」——「所有关系」指的是**关系类型（schema）**，不是**图谱里的实际边（数据）**。两者差几个数量级：

| | 给 LLM 了吗 | 规模 |
|---|---|---|
| schema：节点标签 + 关系类型 + 属性名 | ✅ 给了（`schemas.py:34-69`） | 7 节点 + 10 关系类型 |
| 数据：具体实体、具体每条边 | ❌ 没给 | 数十万级（如 274,066 条关系边） |

Neo4j Browser 里看到的 `Relationships (274,066)` 是**关系实例（边）的总数**，而下面列出的 10 个（`has_symptom`、`recommand_drug`、`drugs_of`…）才是**关系类型**。27 万条边全部分布在这 10 种类型之下。

LLM 要生成的是**查询模板**，不是数据本身：

```
match (d:Disease)-[r:has_symptom]->(s:Symptom) where d.name='感冒' return s.name
```

它只需要知道「存在 `has_symptom` 这种类型、它连接 Disease 和 Symptom」就够了；「感冒具体连着哪些症状」是 **Neo4j 在运行时去 27 万条边里查的**，LLM 全程不碰数据。

量化成本：`format_schema()` 渲染出的 10 种类型约 **80~120 token**，属于必要开销（不给白名单，LLM 会捏造不存在的标签，校验失败重试反而更费）。若把 27 万条边塞给 LLM，则是几百万 token、超上下文、且对生成 Cypher 毫无帮助。

### 6.4 护栏的位置

`FactGuardrail` **不在**工具集合里，而是在 ReAct 循环**结束之后**才调用（`tool_agent.py:94-95`）。原因见《多跳查询-ReAct工具调用技术分析.md》§4.1：护栏若做成工具，LLM 可以选择不调它，从而绕过核查。放在循环外，保证**最终答案必然经过事实核查**。

---

## 7. 完整流程图

```
                    ┌──────────────────────────────────────────────┐
                    │   create_agent 构建的 StateGraph        │
                    │                                              │
  用户问题           │        ┌───────────────────────┐             │
  ────────────────► │        │      agent 节点        │             │
                    │        │  LLM(temperature=0.2)   │             │
                    │        │  + bind_tools(两工具)   │             │
                    │        └───────────┬───────────┘             │
                    │                    │                          │
                    │           有 tool_calls?  ──否──► END         │
                    │                    │是                        │
                    │                    ▼                          │
                    │        ┌───────────────────────┐             │
                    │        │      tools 节点        │             │
                    │        │  search_documents ─►Milvus           │
                    │        │  query_knowledge_graph ─►NL2Cypher   │
                    │        └───────────┬───────────┘             │
                    │                    │                          │
                    │                    └──► 回填 ToolMessage ──┐   │
                    │                              ▲             │   │
                    │                              └── 循环 ─────┘   │
                    └──────────────────────────────────────────────┘
                                     │
                                     │ result["messages"] 完整历史
                                     ▼
              _collect_tool_context(messages) ──► FactGuardrail ──► 最终输出
```

---

## 8. 与 hybrid 模式的流程对比

| 维度 | `--mode hybrid` | `--mode agent` |
|------|----------------|----------------|
| 控制流 | 写死：两路召回无条件执行 | 自主：LLM 实时决策 |
| 是否多跳 | 否 | 是 |
| 是否按需查 | 否（纯问候也查两路） | 是（可跳过） |
| LLM 调用次数 | 生成 1 次 + NL2Cypher 1 次 | 决策 N 次 + NL2Cypher M 次 + 生成 1 次 |
| 成本 | 低、稳定 | 高、上限灵活 |
| 适用问题 | 简单、单跳 | 复杂、多跳、需交叉证据 |

**代码位置对照**：
- hybrid 流程：`application/hybrid_agent.py:101-116`
- agent 流程：`application/tool_agent.py:87-95`

---

## 9. RAG 检索修复：硬 top-k 与相关性过滤

> 起因：`--mode agent` 实测发现，问「感冒症状」时 `search_documents` 返回了「肺纤维化、糖尿病、高血压」等**无关**文献片段。

### 9.1 问题根源：向量检索的「硬 top-k」

原实现（`vectorstore.py:117-121`）用 `similarity_search` + RRF 融合，它**无条件返回「最相似的前 k 个」**，没有相关性阈值。当文献库覆盖的主题与问题不匹配时（库里没有感冒相关文献），它只能把「错得最少的几个」硬凑成 top-k。

上层 `tools.py` 的 `search_documents` 只判断 `if not docs`（是否为空），只要非空就全部返回——于是无关片段一路流到 LLM。

### 9.2 修复：dense 单路 + 余弦阈值过滤 + 分数标注

改后（`vectorstore.py:118-136`）用 `similarity_search_with_score` 走 dense 单路，拿到 IP 内积分数（embedding 已归一化，等价余弦相似度，范围 [-1, 1]）：

- 低于阈值（`tools.py:16` 的 `SEARCH_SCORE_THRESHOLD = 0.7`）的片段直接丢弃；
- 过滤后为空 → 返回「未检索到与当前问题相关的文献。」；
- 保留的片段带「相似度 x.xx」标注，给 LLM 判断依据。

### 9.3 为什么这次没有用 BM25（sparse）

这是本次改动的核心决策，有两层理由：

**技术层（直接原因）——RRF 分数无语义，无法设阈值。**

原来的 dense + sparse 是**先用 RRF 融合**再返回，而 RRF 输出的分数是「排名倒数之和」（reciprocal rank），不是语义相似度——它只告诉你「谁排得靠前」，不告诉你「内容有多相关」。这种分数**没法设「0.4 表示相关」的阈值**。

要拿到能设阈值的语义分数，只能用 dense 单路（IP = 余弦相似度）。所以在「用 RRF 融合」的前提下，「阈值过滤」和「保留 BM25」是**矛盾的**——二选一，本项目选了前者。

**工程层（决策原因）——不为尚未发生的风险做复杂设计。**

- BM25 的价值是「精确术语匹配」（药名、疾病名等关键词硬命中），它解决的是「精确词召不回」的风险；
- 但当前要解决的是「无关内容被硬返回」这个**已确定发生的 bug**；
- 为一个「还没出现的召回问题」去写 dense+sparse 双路融合 + 阈值过滤的复杂逻辑，属于**过度工程**。

**BM25 并未被删除，只是未启用**：索引侧仍然建了 dense + sparse 双字段（`vectorstore.py:24-26` 的 `VECTOR_FIELDS` 没动），将来真遇到「某药名召不回」的 case，再单独跑 sparse 补充、按真实 case 调阈值即可，成本低且更有依据。

### 9.4 补充：只改 `search()` 不够，`load()` 也必须切 dense-only

上一版的修复只把 `search()` 换成了 `similarity_search_with_score`，但 `load()` 仍然带着 `builtin_function=BM25BuiltInFunction()` + `vector_field=["dense","sparse"]`。这会让 langchain-milvus 判定 `_is_multi_vector=True`，于是 `similarity_search_with_score` 内部其实走的是 `hybrid_search`（WeightedRanker 加权融合），在 Milvus Lite 上抛：

```
weighted merge requires 2 weights, got N
```

（重复请求时 N 还会递增。）

所以完整的修复需要两处配合：

- `load()` 只加载 dense 单字段（不传 `builtin_function`、`vector_field="dense"`），让 `_is_multi_vector=False`，走纯 dense 单向量检索；score 由 `_create_search_params` 从 dense 索引读到 `metric_type=IP`，等价余弦相似度。
- `create()` 在全部 `add_documents()` 完成后 `return self.load()`，保证首次建库后同一进程内查询也是 dense 单路。

> **更新（后来）**：上述「阈值过滤 vs 保留 BM25」的二选一，后来通过加 `RETRIEVAL_MODE` 开关（`config.py`）松绑了——默认 dense 单路，设 `MEDICAL_QA_RETRIEVAL_MODE=hybrid` 可切 dense+sparse 双路加权融合（milvus-lite 3.2.0 已支持 hybrid search）。但注意：**hybrid 的融合分数是归一化相对分数（约 [0,1]），不是绝对余弦相似度**，所以 §9.3 说的「融合分数无法设阈值」这个结论仍然成立——切到 hybrid 后，`SEARCH_SCORE_THRESHOLD` 那套绝对阈值过滤就不适用了。

---

## 附录：关键代码位置索引

| 机制 | 文件:行号 |
|------|----------|
| ReAct Agent 构建 | `application/tool_agent.py:55-57` |
| 一次 invoke 与结果提取 | `application/tool_agent.py:89-91` |
| 护栏取证（收集 ToolMessage） | `application/tool_agent.py:64-70` |
| 工具工厂 | `application/tools.py:14-66` |
| 文献检索工具 | `application/tools.py:25-45` |
| 图谱查询工具 | `application/tools.py:47-64` |
| NL2Cypher 全流程 | `domain/graph/nl2cypher.py:73-92` |
| Cypher 双层校验 | `domain/graph/validators.py:13-86` |
| dense 单路加载（load，默认）+ 阈值过滤（search） | `infrastructure/vectorstore.py:109-144` |
| 事实护栏 | `domain/guardrail/fact_guardrail.py:45-76` |
