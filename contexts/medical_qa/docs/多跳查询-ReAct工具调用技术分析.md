# 多跳查询的 ReAct 工具调用 —— 技术分析

> 项目：杏林医疗 AI 问答系统
> 分析主线：`application/tool_agent.py` + `application/tools.py`
> 行号引用均以当前代码为准。

---

## 目录

- [0. 这条主线解决什么问题](#0-这条主线解决什么问题)
- [1. 核心概念：什么是「多跳」+「ReAct」](#1-核心概念什么是多跳react)
- [2. 整体数据流](#2-整体数据流)
- [3. 逐层代码分析](#3-逐层代码分析)
  - [3.1 工具封装 `tools.py`](#31-工具封装-toolspy)
  - [3.2 Agent 构造 `tool_agent.py`](#32-agent-构造-tool_agentpy)
  - [3.3 ReAct 循环的执行](#33-react-循环的执行)
  - [3.4 事实护栏如何拿到多跳全过程的证据](#34-事实护栏如何拿到多跳全过程的证据)
- [4. 关键设计决策与理由](#4-关键设计决策与理由)
- [5. 一个多跳实例的完整走查](#5-一个多跳实例的完整走查)
- [6. 可迁移的通用模式](#6-可迁移的通用模式)
- [7. 局限与可改进方向](#7-局限与可改进方向)
- [附录：相关文件清单](#附录相关文件清单)

---

## 0. 这条主线解决什么问题

在 V2 的 `HybridAgent`（`application/hybrid_agent.py:101-116`）里，问答流程是**写死的**：

```
用户问题 → RAG 召回 ─┐
                     ├─ 拼接 → LLM 生成 → 护栏
用户问题 → 图谱召回 ─┘
```

无论问题是什么，两路召回都**无条件执行一遍**。这带来三个问题：

1. **多跳推理做不了**。真实问题是「先知道 A，才能查 B」的链式依赖，例如「感冒吃什么药？这些药哪个厂家生产的？」——第二步依赖第一步的返回结果，写死的流水线无法表达这种「查一次 → 看结果 → 再决定下一步」的循环。
2. **浪费算力**。问「你好」也会去跑一遍 Milvus + 一次 NL2Cypher（各一次 LLM 调用）。
3. **召回结果可能互相干扰**。把无关的图谱事实和文献一起塞给 LLM，反而稀释了关键证据。

`ToolCallingAgent`（`application/tool_agent.py:33-95`）用 **LangGraph 的 ReAct Agent** 把「固定流水线」升级为「LLM 自主决策的控制流」。这是整个项目架构演进的终点，也是本文分析的核心。

---

## 1. 核心概念：什么是「多跳」+「ReAct」

**多跳查询（multi-hop query）**：答案不能由单次检索直接得到，需要把上一次的输出作为下一次的输入，串成一条推理链。在本项目里表现为两种：

- **图谱内多跳**：`疾病 →(recommand_drug)→ 药品 →(drugs_of)→ 生产商`，一条 Cypher 其实能一次查完，但若 LLM 只生成一步，就需要二次查询补全。
- **跨工具多跳**：`先查图谱拿到疾病名 → 再拿疾病名去检索医学文献`，这是两个异构数据源（Neo4j / Milvus）之间的接力。

**ReAct（Reasoning + Acting）**：LLM 交替进行「思考（reason）→ 调用工具（act）→ 观察结果（observe）」，直到它认为自己能回答了，再输出最终答案。每一步的「观察结果」都会回填到上下文，成为下一步推理的依据——这正是多跳能成立的根本机制。

---

## 2. 整体数据流

```
                    ┌─────────────────────────────────────────┐
                    │        LangGraph create_agent      │
用户问题 ──────────►│  LLM (temperature=0.2)  ⟵── bind_tools ──┤
                    │   │  ▲                                   │
                    │   │  │ 工具调用 / 观察结果               │
                    │   ▼  │                                   │
                    │  [search_documents]  ← Milvus dense     │
                    │  [query_knowledge_graph] ← NL2Cypher     │
                    └─────────────────────────────────────────┘
                              │  最终 answer
                              ▼
                    _collect_tool_context(messages)  ──►  FactGuardrail ──► 输出
```

关键点：**护栏不参与 ReAct 循环**，它在循环结束后对最终答案做一次性核查（见 §3.4）。

---

## 3. 逐层代码分析

### 3.1 工具封装 `tools.py`

`build_tools(store, nl2cypher)`（`application/tools.py:14-66`）是**依赖注入工厂**，把领域能力包装成 LangChain 的 `@tool`：

```python
def build_tools(store, nl2cypher):
    @tool
    def search_documents(query: str, k: int = 5) -> str:
        """..."""
        try:
            docs = store.search(query, k=k)
        except Exception as e:
            return f"文献检索暂时不可用（{e}）"
        if not docs:
            return "未检索到相关文献。"
        parts = [f"【来源: {doc.metadata.get('source')} 第{doc.metadata.get('page')}页】\n{doc.page_content}" for doc in docs]
        return "\n\n---\n\n".join(parts)

    @tool
    def query_knowledge_graph(question: str) -> str:
        """..."""
        try:
            result = nl2cypher.answer(question)
        except Exception as e:
            return f"图谱查询暂时不可用（{e}）"
        if result.get("validated") and result.get("answer"):
            return result["answer"]
        errors = result.get("errors") or []
        reason = "；".join(str(e) for e in errors[:3]) if errors else "未查到相关实体或关系"
        return f"图谱查询无结果（原因：{reason}）"

    return [search_documents, query_knowledge_graph]
```

这里有三个值得单独强调的设计决策：

**① 工具返回值统一是「可读字符串」，不是异常。**

ReAct Agent 对工具抛异常的处理不友好——一旦抛异常，LLM 往往不知道如何恢复，可能反复重试同一工具进入死循环。这里把**所有失败都折叠成一段人话**（`文献检索暂时不可用（...）`、`图谱查询无结果（原因：...）`），让 LLM 把「失败」当作一条普通观察结果来处理，从而能自主转向别的工具或直接承认无法回答。这是 Agent 工具设计的核心实践。

**② 工具返回带「出处」元数据。**

`search_documents` 把 `source` + `page` 拼进返回文本（`tools.py:42-44`），这让后续的护栏和最终答案都能追溯到原文出处，是医疗场景可追溯性的硬要求。

**③ `query_knowledge_graph` 返回的是「校验通过后的 answer」，并把校验失败原因一并暴露。**

它直接消费 `NL2Cypher.answer()` 返回的 `{cypher, validated, errors, results, answer}`（见 `domain/graph/nl2cypher.py:73-92`），`validated=False` 时把前 3 条 error 透传给 LLM。这让 Agent 能**理解「为什么没查到」**（是 Cypher 非法？还是实体不存在？），从而做出更聪明的下一步决策。

---

### 3.2 Agent 构造 `tool_agent.py`

`application/tool_agent.py:36-62`：

```python
def __init__(self, enable_guardrail: bool = True):
    # ... 初始化 Milvus（复用 RAGAgent 的加载逻辑）
    self.nl2cypher = NL2Cypher(llm=OpenAILlm(), graph=Neo4jGraph())

    self.llm = create_llm(temperature=0.2)          # ← 关键：低温
    self.agent = create_agent(
        self.llm, build_tools(self.store, self.nl2cypher), system_prompt=SYSTEM_PROMPT
    )

    self.enable_guardrail = enable_guardrail
    if enable_guardrail:
        self.guardrail = FactGuardrail(OpenAILlm())
```

两个关键决策：

**① `temperature=0.2`（对比 RAG 的默认 0.7，见 `infrastructure/llm.py:10`）。**

工具调用 Agent 对温度的敏感度远高于纯生成：温度一高，LLM 就倾向于「乱调工具」——该查文献时查图谱、该停时继续调，甚至凭空编造一个工具名（导致 `tool_call` 校验失败）。降到 0.2 是**用确定性换稳定性**，减少幻觉式工具调用（注释 52 行也点明了这点）。

**② `create_agent` 会自动绑定工具（旧版 `create_react_agent` 里叫 `bind_tools`）。**

把两个 `@tool` 的 name/description 序列化成 JSON Schema 注入 API 请求，LLM 据此决定「要不要调、调哪个、传什么参数」。这里 tool 的 **docstring 质量直接决定调用准确率**——注意 `tools.py:26-31` 和 `47-51` 的 docstring 都写清了「适合回答什么类型的问题」，这是在给 LLM 做「路由提示」。

---

### 3.3 ReAct 循环的执行

`application/tool_agent.py:87-95`：

```python
def chat_main(self, sentence: str) -> str:
    result = self.agent.invoke({"messages": [("user", sentence)]})
    messages = result["messages"]
    answer = messages[-1].content if messages else ""

    tool_context = self._collect_tool_context(messages)
    return self._guard(answer, tool_context)
```

一次 `invoke` 内部会展开成多轮「LLM → tool → LLM → tool → …」直到 LLM 输出 `AIMessage`（不含 tool_calls）为止。**多跳就发生在这个循环里**，`messages` 列表完整记录了每一步：

```
HumanMessage
  → AIMessage(tool_calls)
  → ToolMessage
  → AIMessage(tool_calls)
  → ToolMessage
  → AIMessage(最终回答)
```

多跳之所以能成立，靠的是 LangGraph 的两个机制：

- **状态累积**：每次 `ToolMessage` 都会 append 进 `messages`，LLM 下一步能看到**全部历史**（含上一跳的工具结果），于是能基于中间结果继续推理。
- **观察驱动**：LLM 收到第一跳结果后，发现「信息还不够」或「结果引出了新问题」，就会发起第二次 `tool_call`，参数往往是上一跳返回里的实体名。

---

### 3.4 事实护栏如何拿到「多跳全过程的证据」

`application/tool_agent.py:64-70`：

```python
def _collect_tool_context(self, messages: List) -> str:
    parts = []
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.content:
            parts.append(msg.content)
    return "\n\n".join(parts)
```

这是容易被忽略但设计很到位的一处：**护栏核查的不是「最终答案 vs 单个召回」，而是「最终答案 vs 多跳过程中所有工具的返回」**。一个多跳问题的答案可能综合了第 1 跳的图谱事实和第 2 跳的文献片段，只有把**所有 `ToolMessage` 拼起来**作为参考上下文，`FactGuardrail.check()` 才能正确判断每个陈述「有没有依据」。

配套的 `_guard`（`tool_agent.py:72-85`）沿用了 HybridAgent 的同一套逻辑：`grounded=False` 时**追加提醒而非拦截**，并列出前 5 条无依据陈述：

```python
note = "\n\n（提醒：以上回答中部分内容（{items}）在当前知识库中未找到直接依据，请谨慎参考。）"
```

---

## 4. 关键设计决策与理由

### 4.1 为什么护栏不放进工具集合里？

`tools.py` 只暴露 `search_documents` 和 `query_knowledge_graph` 两个工具，`FactGuardrail` 是**独立在循环之后**调用的。如果护栏也做成一个工具，会引入一个致命风险：**LLM 可以选择不调用它**——Agent 完全可以「查完直接答」，跳过事实核查。把护栏放到循环外，保证**无论 Agent 走了哪条路径、调了几次工具，最终答案都必然经过核查**。这是「安全机制不交给 LLM 自主决定」的原则，与 V2 里 `HybridAgent._guard` 放在 `chat_main` 末尾是同一思想（`hybrid_agent.py:115-116`）。

### 4.2 为什么工具要「降级」而不是「失败」？

见 §3.1 ①。核心是**让 Agent 具备韧性（resilience）**：一个数据源挂了，另一个还能用；两个都挂了，Agent 还能诚实回答「我查不到」。如果工具抛异常，LangGraph 的 ReAct 默认会陷入「反复重试」或直接中断，用户体验远差于一段坦诚的说明。

### 4.3 为什么温度用 0.2 而生成用 0.7？

工具调用的**动作正确性**比**文采多样性**更重要。0.2 让「该调哪个工具、传什么参数」稳定可控；而最终的文字生成交给同一个模型，0.2 下也不至于太死板，因为医疗场景本就要求严谨克制。这是一个「同一模型、不同温度分工」的典型权衡。

### 4.4 为什么复用领域能力，而不是重写？

`ToolCallingAgent` 没有重写检索/查询逻辑，而是复用 `MilvusVectorStore.search()`（dense 单路[默认] + 阈值过滤，`vectorstore.py:126-144`）和 `NL2Cypher.answer()`（生成→校验→执行→格式化，`nl2cypher.py:73-92`）。这体现 DDD 分层收益：**领域能力（NL2Cypher）与基础设施能力（Milvus 检索）都是稳定的、可被不同应用编排层组合复用的**。V2 的 `HybridAgent` 和 V3 的 `ToolCallingAgent` 都复用同一套底层能力，只是编排方式从「写死」变成「自主」。

---

## 5. 一个多跳实例的完整走查

以「感冒吃什么药？这些药分别是哪个厂家生产的？」为例（对应 schema 的 `recommand_drug` + `drugs_of` 两条关系，见 `schemas.py:60,67`）：

| 轮次 | message 类型 | 内容（示意） |
|------|-------------|-------------|
| 0 | HumanMessage | 感冒吃什么药？这些药分别是哪个厂家生产的？ |
| 1 | AIMessage(tool_calls) | LLM 决定调 `query_knowledge_graph("感冒推荐药品")` |
| 2 | ToolMessage | `NL2Cypher` 生成 `match (d:Disease)-[r:recommand_drug]->(n:Drug) where d.name='感冒' return n.name`，校验通过，返回「对乙酰氨基酚、布洛芬、…」 |
| 3 | AIMessage(tool_calls) | LLM 观察到有多个药名，**发起第二跳**：`query_knowledge_graph("对乙酰氨基酚 布洛芬 生产厂家")` |
| 4 | ToolMessage | 返回「对乙酰氨基酚→XX药业、布洛芬→YY药业、…」 |
| 5 | AIMessage | 综合两跳结果，生成最终答案 |

**关键观察**：第 3 步的 `tool_calls` 是 LLM 在看到第 2 步结果后**自主发起的**，参数是从上一跳返回值里提取的药名。这正是「写死流水线」做不到、而 ReAct 天然支持的多跳。如果第一跳的 Cypher 校验失败（比如 LLM 生成了不存在的 `drugs_of` 方向），`query_knowledge_graph` 会返回「图谱查询无结果（原因：…）」，LLM 会据此改写成正确方向再查一次——**自纠错**能力也是 ReAct 的附加值。

---

## 6. 可迁移的通用模式

这套代码提炼出的、可直接套用到其他 Agent 项目的模式：

1. **工具返回可读字符串而非抛异常** —— 让 LLM 把失败当观察结果。
2. **工具 docstring 即路由说明** —— 写清「适合什么场景」，决定路由准确率。
3. **低温走工具、高温做生成** —— 同一模型按任务分温度。
4. **安全机制放循环外** —— 不把「必须执行」的步骤交给 LLM 决定。
5. **依赖注入工具工厂**（`build_tools`）—— 让 Agent 可单测、可 mock。
6. **保留完整 messages 历史** —— 既是多跳推理的载体，也是事后审计/护栏的证据源。

---

## 7. 局限与可改进方向

> 本节仅作分析，未对代码做任何改动。

1. **无最大跳数/预算控制**：`create_agent` 默认 `recursion_limit` 较高，极端情况下 LLM 可能循环调用同一工具不收敛。生产上通常需要限制最大步数或 token 预算。
2. **护栏上下文是全量拼接**（`_collect_tool_context`）：多跳多、ToolMessage 长时，参考上下文会超长，可能稀释核查精度，甚至超护栏模型的上下文窗口。可考虑只取关键证据或做摘要。
3. **工具数量少、无参数校验反馈**：当前只有 2 个工具，`create_agent` 依赖 LLM 自己约束参数；若工具增多，通常需引入结构化输出（如 `with_structured_output`）来约束参数格式。
4. **`query_knowledge_graph` 每次都是单跳 Cypher**：真正的图谱内多跳（如一次查完 `疾病→药品→生产商`）依赖 LLM 能否一次生成多跳 Cypher；若它拆成多次调用，会多花 LLM 往返。这是「LLM 生成的 Cypher 复杂度」与「ReAct 自主分步」之间的权衡。

---

## 附录：相关文件清单

| 文件 | 角色 | 关键位置 |
|------|------|---------|
| `application/tool_agent.py` | ReAct Agent 编排 | `33-95` |
| `application/tools.py` | 工具封装工厂 | `14-66` |
| `application/hybrid_agent.py` | V2 双路融合（对照组） | `101-116` |
| `domain/graph/nl2cypher.py` | NL2Cypher 全流程 | `73-92` |
| `domain/graph/validators.py` | Cypher 双层校验 | `13-86` |
| `infrastructure/vectorstore.py` | dense 单路检索（默认）+ 阈值过滤 | `126-144` |
| `domain/guardrail/fact_guardrail.py` | 事实护栏 | `45-76` |
| `infrastructure/llm.py` | LLM 工厂 / 端口适配器 | `10-44` |
