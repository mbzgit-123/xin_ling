# 杏林医疗 AI 问答系统 —— DDD 架构分析

> 本文档基于端口-适配器重构后的代码，分析项目如何落地领域驱动设计（Domain-Driven Design, DDD）的核心思想，以及这些设计带来的实际收益。

## 目录

- [一、总体判断](#一总体判断)
- [二、DDD 核心思想在哪些地方体现](#二ddd-核心思想在哪些地方体现)
  - [1. 分层架构](#1-分层架构)
  - [2. 端口-适配器 / 依赖倒置](#2-端口-适配器--依赖倒置)
  - [3. 应用服务 + 组合根](#3-应用服务--组合根)
  - [4. 领域服务](#4-领域服务)
  - [5. 值对象](#5-值对象)
  - [6. 统一语言](#6-统一语言)
  - [7. 防腐层](#7-防腐层)
  - [8. 工厂模式 + 依赖注入](#8-工厂模式--依赖注入)
- [三、带来了什么好处](#三带来了什么好处)
- [四、诚实的边界：哪些 DDD 概念没有体现](#四诚实的边界哪些-ddd-概念没有体现)
- [五、架构选型：MVC 还是 DDD？](#五架构选型mvc-还是-ddd)
- [六、DDD 与 Agent 架构的关系](#六ddd-与-agent-架构的关系)

---

## 一、总体判断

这个项目落地的是 **「战术 DDD（Tactical DDD）+ 六边形架构（端口-适配器）」的轻量版本**，核心价值集中在 **分层 + 依赖倒置 + 统一语言**，而不是完整的战略 DDD（限界上下文、聚合、领域事件等）。

一句话概括架构：`interfaces → application → domain` 单向依赖，`infrastructure` 反过来**实现** domain 定义的端口，`fallback/` 作为防腐层隔离旧系统。

```
interfaces/     接口层      web.py（FastAPI）+ cli.py（命令行）
application/    应用层      4 个 Agent + tools.py（编排用例）
domain/         领域层      ports.py + graph/ + guardrail/
infrastructure/ 基础设施    llm.py + graph.py + embeddings.py + vectorstore.py + build_graph.py + cache.py
fallback/       防腐层      第一代旧流水线（隔离）
```

---

## 二、DDD 核心思想在哪些地方体现

### 1. 分层架构

目录本身即分层，且依赖严格单向。

关键约束：领域层 `import` 里**没有任何** `openai`、`neo4j`、`langchain` SDK，只有自己的模块和 `typing` / `pydantic`。这靠的是下面第 2 点的端口抽象。

#### 1.1 领域层 vs 应用层：两条判据

「一个类该放 `domain/` 还是 `application/`」不是凭感觉，而是看两条，两条**同时**指向领域层才能进领域层：

1. **依赖谁**：它 import 的是自己定义的**端口**（`domain/ports.py` 的 `Protocol`），还是 `infrastructure/` 里的**具体适配器**（`OpenAILlm` / `Neo4jGraph`）？import 具体实现的，不能进领域层——那会破坏依赖倒置。
2. **表达什么**：它封装的是**可复用的业务规则/能力**，还是某个**具体用例的一次性编排流程**？前者进领域，后者进应用。

用这套判据逐一看四个典型类，全部自洽：

| 类 | 依赖谁 | 表达什么 | 落位 |
|---|---|---|---|
| `FactGuardrail` | 只 import `ports.LLM`（`fact_guardrail.py:10`），构造注入 `llm: LLM` | 「答案必须可溯源」的防幻觉业务规则，被 hybrid / agent 复用 | `domain/guardrail/` |
| `NL2Cypher` | 只 import `ports.LLM` + `ports.GraphStore`（`nl2cypher.py:14`） | 「自然语言 → 安全图查询」的领域能力，被三条路线复用 | `domain/graph/` |
| `HybridAgent` | import `infrastructure` 的 `OpenAILlm` / `Neo4jGraph`（`hybrid_agent.py:10-11`） | 「双路召回 → 融合 → 护栏」的一次用例编排 | `application/` |
| `NL2CypherAgent` | import `infrastructure`（`nl2cypher_agent.py:5-6`）+ `fallback`（`:4`） | 「主路径 NL2Cypher，失败回退旧流水线」的产品决策 | `application/` |

**最有说服力的一组对照是 `NL2Cypher` vs `NL2CypherAgent`**——名字几乎一样，却分属两层：

- `domain/graph/nl2cypher.py` 的 `NL2Cypher` 只回答「给你一句自然语言，返回图谱事实」这一个领域问题，不关心失败怎么办、要不要兜底、和谁组合，所以是**领域服务**。
- `application/nl2cypher_agent.py` 的 `NL2CypherAgent` 做的是产品决策——「主路径失败回退旧流水线」，并当场把 `OpenAILlm()` / `Neo4jGraph()` 塞进领域服务里，所以是**应用编排（组合根）**。

#### 1.2 一个易误解的点：领域服务也能编排多步

「领域服务 vs 应用服务」的分水岭**不是步骤多不多**，而是「这段逻辑是稳定可复用的业务能力，还是某个产品的一次性编排」。

`NL2Cypher.answer()`（`nl2cypher.py:73-92`）内部编排了「生成 → 校验 → 执行 → 格式化」四步，但它仍是领域服务——因为每一步都落在领域内（生成靠 prompt+schema、校验靠规则、执行靠 `GraphStore` 端口），且整段表达的是可复用业务能力。而 `HybridAgent.chat_main()` / `NL2CypherAgent.chat_main()` 是应用编排，因为它们做的是「组合哪些数据源、按什么顺序、失败怎么降级」这些产品层面的用例决策。

### 2. 端口-适配器 / 依赖倒置

`domain/ports.py` 用 `typing.Protocol` 定义了领域层所需的**抽象能力**：

- `LLM` 端口（`ports.py:10`）：`complete(system, user, ...) -> str`
- `GraphStore` 端口（`ports.py:19`）：`query(cypher)` / `explain(cypher)` / `close()`

基础设施层提供**适配器实现**：

- `infrastructure/llm.py:24` 的 `OpenAILlm(LLM)` —— 封装 OpenAI 兼容接口（DeepSeek）
- `infrastructure/graph.py:11` 的 `Neo4jGraph(GraphStore)` —— 封装 Neo4j Driver

领域对象通过**构造注入**接收端口，而非自己 new 具体实现：

- `NL2Cypher.__init__(self, llm: LLM, graph: GraphStore)`（`nl2cypher.py:52`）
- `FactGuardrail.__init__(self, llm: LLM)`（`fact_guardrail.py:48`）
- `CypherValidator.__init__(self, graph)`（`validators.py:71`，用 `graph.explain` 做只读校验）

这是标准的**依赖倒置原则（DIP）**：依赖方向从「领域 → 基础设施」倒置为「基础设施 → 领域」。领域层只依赖自己定义的抽象。

### 3. 应用服务 + 组合根

应用层的 4 个 Agent（`HybridAgent`、`RAGAgent`、`NL2CypherAgent`、`ToolCallingAgent`）就是 DDD 的**应用服务**——它们不承载业务规则，只负责**编排**：

- 组装领域对象（组合根职责）：`hybrid_agent.py:46` 里 `NL2Cypher(llm=OpenAILlm(), graph=Neo4jGraph())`
- 调度用例流程：双路召回 → 融合生成 → 护栏核查（`hybrid_agent.py:101`）

`interfaces/cli.py:14` 的 `_build_agent(mode)` 和 `application/tools.py:14` 的 `build_tools(store, nl2cypher)` 也都是装配/工厂逻辑，把「谁依赖谁」的 wiring 收敛到少数几个入口。

### 4. 领域服务

几个类是无状态的**领域服务**，封装了不属于实体/值对象的业务逻辑：

- `NL2Cypher`（`nl2cypher.py:51`）：封装「自然语言 → Cypher 生成 → 校验 → 执行 → 格式化」完整流程，这是「把自然语言转图谱查询」这一领域能力本身。
- `CypherValidator` / `RuleBasedValidator`（`validators.py:13,68`）：封装「生成的 Cypher 是否安全合法」的领域规则——拒绝 `DROP/DELETE/SET` 等破坏性关键字、必须以读查询开头、label/关系类型必须在 schema 内。
- `FactGuardrail`（`fact_guardrail.py:45`）：封装「答案是否有据可依」的事实核查规则。

这些业务规则是纯领域逻辑，与 SDK 无关，可独立复用和测试。

### 5. 值对象

`domain/graph/schemas.py` 用 Pydantic `BaseModel` 定义不可变值对象：

- `NodeSchema` / `RelationshipSchema` / `GraphSchema`（`schemas.py:15-29`）
- `MEDICAL_GRAPH_SCHEMA`（`schemas.py:34`）—— 7 类节点 + 10 类关系，作为整个系统的「图谱契约」

值对象带来类型校验和自描述性：LLM 生成的 Cypher 中的 label/关系类型必须与这份 schema 对齐（`validators.py:53` 用 `schema.nodes` / `schema.relationships` 做合法性校验）。

### 6. 统一语言

这是贯穿全项目的隐性 DDD 特征。领域词汇在**数据源、Neo4j、schema、变量名、prompt** 中完全一致：

- 节点：`Disease / Drug / Food / Symptom / Check / Department / Producer`
- 关系：`has_symptom / recommand_drug / no_eat / do_eat / need_check / belongs_to / drugs_of / acompany_with`

同一套词出现在：`schemas.py` 的 label 定义、`infrastructure/build_graph.py` 的变量名（`drugs`、`foods`、`symptoms`…，`infrastructure/build_graph.py:36-43`）、`prompts.py` 的 few-shot 示例（`prompts.py:22-29`）。代码本身就是领域术语表，医学背景的人能直接读懂。

### 7. 防腐层

`fallback/` 目录是典型的 ACL，隔离**第一代旧流水线**（`question_classifier_v2` → `question_parser_v2` 规则拼 Cypher → `answer_search_v2` → Qwen 兜底）：

- `NL2CypherAgent`（`nl2cypher_agent.py:18`）新主路径失败时，降级调用 `self.fallback.chat_main()`（`xing_lin`）。
- 旧系统那套混乱概念（`res_classify`、`res_sql`、if/elif 拼 Cypher）被**关在 fallback 里**，不污染新领域模型；新模型通过一个清晰入口接入旧系统。

这允许**渐进式替换**：主路径逐步成熟，旧系统只作为兜底，最终可以整体删除 fallback。

### 8. 工厂模式 + 依赖注入

- `create_llm()`（`infrastructure/llm.py:10`）、`create_embeddings()`（`infrastructure/embeddings.py:8`）：工厂封装复杂对象的创建与配置，隔离 `config` 细节。
- 构造注入贯穿：`NL2Cypher(llm, graph)`、`FactGuardrail(llm)`、`CypherValidator(graph)`、`build_tools(store, nl2cypher)`。

---

## 三、带来了什么好处

### 1. 可测试性（最直接、已有证据的收益）

端口抽象 + 注入让领域服务可以用 Fake 实现独立单测，不需要真实 LLM/Neo4j：

- `tests/test_ports.py` 用 `FakeLLM`（返回预设文本/可抛异常）和 `FakeGraphStore`（记录 query/explain/close 调用）直接验证了 `FactGuardrail` 的「有据/无据/空上下文/坏 JSON」和 `NL2Cypher` 的「成功/危险 Cypher 拒绝/执行失败/close 委托」共 8 项断言。

重构前领域层直接 new `OpenAI()` / `Neo4j driver`，这些逻辑**根本无法脱离外部服务测试**——这就是端口-适配器带来的质变。

### 2. 可替换性 / 可维护性

- **换 LLM**：`OpenAILlm` 已兼容任意 OpenAI 协议服务，换供应商只改 `config.py` 的 `base_url/model`，领域层零改动。
- **换图数据库**：Neo4j → 其他图库，只需新写一个 `GraphStore` 适配器，`NL2Cypher`、`validators` 完全不用动。
- 依赖倒置让「变化最多的部分（外部 SDK）」不影响「最稳定的部分（领域规则）」。

### 3. 领域纯粹性 / 单一职责

领域层只表达**业务规则**（怎么校验 Cypher、怎么核查事实），不掺和「怎么调 HTTP」「怎么连数据库」。每个类职责单一、可独立理解：

- 想知道「图谱问答安全校验」只看 `validators.py`；
- 想知道「答案防幻觉」只看 `fact_guardrail.py`；
- 想知道「SDK 怎么接」才去看 `infrastructure/`。

### 4. 渐进式演进与降级

防腐层让新旧两代系统共存：新 NL2Cypher 主路径 + 旧流水线兜底（`nl2cypher_agent.py`），以及多层降级策略（护栏解析失败降级放行、图谱失败降级空结果、工具失败降级提示）。系统可以在不中断服务的前提下逐步替换旧代码。

### 5. 与业务对齐（统一语言）

医学领域词汇直接映射到代码结构，降低了领域专家与开发者之间的沟通成本——schema 就是图谱契约，变量名就是实体名，代码即文档。

---

## 四、诚实的边界：哪些 DDD 概念没有体现

为避免过度解读，需要说明这是 **DDD-lite**，以下经典 DDD 元素**并未落地**：

1. **无显式限界上下文（Bounded Context）与上下文映射（Context Map）**：只有一个医疗问答上下文，fallback 是隐式 ACL，但没有正式的多上下文建模。
2. **无聚合（Aggregate）/ 实体（Entity）/ 领域事件（Domain Event）**：`Disease`、`Drug` 等医学实体只是 Neo4j 节点和 schema 值对象，**没有对应的领域实体类**，也没有聚合根、不变量守卫、领域事件。
3. **Milvus 未走端口抽象**：`infrastructure/vectorstore.py:78` 的 `MilvusVectorStore` 已迁至基础设施层（位置正确），但仍未像 LLM / 图存储那样抽象出 `VectorStore` 端口，应用层直接 `import` 具体类。换向量库时仍需改动应用层。
4. **无显式仓储（Repository）接口**：数据访问通过 `MilvusVectorStore` / `Neo4jGraph` 这类类完成，但没有统一的仓储抽象契约。

**结论**：本项目最扎实的 DDD 成就是 **分层 + 端口-适配器（依赖倒置）+ 统一语言 + 防腐层**，收获的核心好处是**可测试性、可替换性、领域纯粹性与渐进演进**；它是一个工程上务实、干净的「战术 DDD + 六边形架构」实践，而非完整的战略 DDD。

---

## 五、架构选型：MVC 还是 DDD？

### 结论

**MVC 不适合，完整 DDD 过度，现在这套「战术 DDD / 分层 + 端口-适配器」恰好合适。** 这个项目既不是典型的 MVC 场景，也够不上完整 DDD，它落在一个正确的中间态。

### MVC 和 DDD 各自在解决什么问题

| | MVC | DDD |
|---|---|---|
| **要解决的问题** | 「如何组织**展示/UI**应用」 | 「如何**建模领域逻辑**」 |
| **复杂度的位置** | 视图交互、请求流转 | 业务规则、领域对象 |
| **Model 的形态** | 常是贫血模型（数据 + 少量逻辑） | 充血模型（业务规则住在领域里） |
| **典型场景** | 表单 CRUD、内容页、后台管理 | 有复杂业务规则的交易/专业系统 |

MVC 的强项是**把「请求 → 查数据 → 渲染视图」这条路理清楚**；DDD 的强项是**把「专业/业务规则」和技术细节隔离开**。

### 为什么 MVC 不适合这个项目

核心原因一句话：**这个项目的复杂度不在展示层，而在领域层；而 MVC 对领域逻辑的建模恰恰是弱项。**

1. **接口层已经薄到不需要 MVC 的 View/Controller**。`web.py` 只有两个端点（`/health`、`/v1/chat`），`cli.py` 只是一个交互循环，没有视图模板、没有复杂页面流转。MVC 要解决的「视图组织」问题在这里几乎不存在。
2. **真正的复杂度全在领域层**：
   - `nl2cypher.py` 的「生成 → 规则+EXPLAIN 校验 → 执行 → 格式化」流程
   - `validators.py` 的破坏性关键字拦截、schema 合法性校验
   - `fact_guardrail.py` 的答案事实核查
   - `vectorstore.py` 的 dense 单路检索（默认，可切 hybrid 双路）+ 余弦阈值过滤

   如果硬套 MVC，这些逻辑会**无处安放**——要么塞进 Controller（变成上帝控制器），要么塞进贫血 Model（失去封装），要么堆进一个巨大的 Service。结果就是业务规则散落、难测试、难复用。
3. **三个外部依赖需要隔离**：Neo4j + Milvus + DeepSeek。端口-适配器能把这些关进基础设施层，领域层一行 SDK 都不碰（`ports.py` 已经做到）。MVC 没有依赖倒置的机制，容易到处 `import openai`/`neo4j`，换个供应商要改一堆文件。

### 为什么 DDD（战术层面）对，但完整 DDD 又过度

**对的部分**：这个项目的复杂性确实是「领域性」的——怎么检索医学文献、怎么把自然语言安全地转成图谱查询、怎么判断答案是否违背医学事实，这些是医学问答领域的专业知识，值得用 DDD 的分层 + 依赖倒置来保护（可测试性已被 `tests/test_ports.py` 证明）。

**过度的部分**：上一节（第四节）已经分析过，它**不需要**聚合、实体、领域事件——因为这是一个**纯查询系统**，没有状态变化、没有业务不变量、没有写操作副作用链。上完整 DDD 战术模式就是拿写系统的工具做读系统的事。

### 精确的定位

```
MVC 视角看它：  Model(=domain+infrastructure) / View(≈interfaces) / Controller(≈application)
               —— 但 View 退化成两个端点，Controller 更像是 DDD 的"应用服务"

它实际是：    分层架构 + 六边形（端口-适配器）
               = DDD 的分层思想 + 依赖倒置，去掉 DDD 的聚合/实体/领域事件
```

也就是说，这个项目真正在用的，是 **DDD 和 Clean Architecture 都共享的那套内核**——「领域层独立 + 依赖倒置 + 分层」，而这套内核对它来说是最优解。

### 一句话判断标准

> **复杂度在展示层 → MVC；复杂度在业务/领域规则 → DDD；纯读无状态的查询系统 → 分层 + 端口适配器（现状）。**

这个项目属于第三种。真要往完整 DDD 走，得先出现「有状态变化 + 有业务不变量」的写功能（用户、问诊记录、随访等）——那时再新建限界上下文，独立引入实体/聚合/领域事件即可，现有查询侧不用动。

所以结论很明确：**维持现状（战术 DDD + 端口-适配器）是对的，不要退回到 MVC，也不要急着上完整 DDD。**

---

## 六、DDD 与 Agent 架构的关系

### 两个正交的维度

DDD 和 Agent 架构不是二选一，而是回答两个**不同层次**的问题：

| 维度 | 回答的问题 | 在这个项目里的位置 |
|---|---|---|
| **DDD / 分层架构** | 代码**怎么组织**（依赖方向、模块边界、领域逻辑放哪） | 贯穿全局，是「骨架」 |
| **Agent 架构** | 系统**怎么决策运行**（LLM 是否自主选工具、多轮推理） | 只在 `application/tool_agent.py` 一个服务里 |

两者是**正交叠加**的——DDD 决定「代码住在哪一层、依赖谁」，Agent 决定「运行时怎么自主决策」，互不冲突。

### 当前项目里，两者各在哪

```
DDD 分层（骨架，贯穿全局）           Agent 架构（大脑，只在 application 层）

interfaces/  web.py + cli.py
application/ ──────────────────┐
   ├─ hybrid_agent.py          固定流水线：召回→生成→护栏（非 Agent）
   ├─ rag_agent.py             固定流水线（非 Agent）
   ├─ nl2cypher_agent.py       固定流水线 + 兜底（非 Agent）
   └─ tool_agent.py            ★ ReAct Agent（LLM 自主决策）← Agent 架构
domain/       NL2Cypher / FactGuardrail / MilvusVectorStore / CypherValidator
infrastructure/  llm.py + graph.py + cache.py
```

关键点：

1. **`tool_agent.py:55` 用了 `create_agent`** —— Agent 架构（ReAct）真实存在，不是没有。
2. 但 **`ToolCallingAgent` 本身又是 DDD 应用层的一个服务**，遵守同样的分层（在 application 层、调用 domain 能力）。
3. 它调用的两个工具 `search_documents` / `query_knowledge_graph`（`tools.py`）**包装的还是 domain 层的能力**。

所以 **Agent 是「长在」DDD 骨架上的**：DDD 决定它住在哪一层，Agent 决定它运行时怎么自主决策。

### 为什么容易「感觉完全是 DDD」

1. **DDD 骨架太显眼**：四层目录 + 端口适配器贯穿每一个文件，视觉上全是分层。
2. **Agent 太轻**：`tool_agent.py` 用的是 `create_agent` 这个 prebuilt 现成版，只有 2 个工具、单轮无状态，没有自定义图、多节点、记忆/规划/反思/多智能体。
3. **领域层代码占大头**：`domain/` 里的 NL2Cypher、FactGuardrail、validators 既不是 DDD 战术（聚合/实体），也不是 Agent，是纯粹的「领域能力」，被 hybrid 和 agent 两种编排方式共同复用。

### 结论

> **这个项目是「DDD 分层 + 一个轻量 Agent」的组合，不是二选一。**

- 从**代码组织**看 → 是 DDD（分层 + 端口适配器）
- 从 **agent 模式**运行时看 → 是 Agent（ReAct 自主决策）
- 从 **hybrid 模式**运行时看 → 是固定流水线（连 Agent 都不是）

这也恰恰是 DDD 分层的价值：**骨架稳定，Agent 这种「编排策略」可以独立演进、独立替换**——想换更强的 Agent 架构（加规划、加反思、加多智能体），改的只是 application 层，领域能力照旧复用。

---

## 附：后续可推进的重构点

1. **RAG 侧抽端口**：为向量库也定义 `VectorStore` 端口（`search` / `create` / `load`），把 `MilvusVectorStore` 下沉为 infrastructure 适配器，彻底消除领域层对 `langchain_milvus` / `pypdf` 的直接依赖，与 LLM、图存储保持对称。
2. **显式仓储接口**：统一数据访问契约，让应用层通过接口访问存储，进一步降低耦合。
