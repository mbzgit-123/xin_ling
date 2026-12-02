# 杏林医疗 AI 问答系统（升级版）

> 基于 Neo4j 知识图谱 + Milvus 向量检索（RAG）+ 大模型生成 的医疗问答系统。
> 本版为**第二代升级架构**：在旧「规则拼 Cypher」流水线之上，叠加了 RAG 召回、
> NL2Cypher、事实护栏与 Redis 缓存，并按四层分层架构重新组织代码。
> 第一代流水线（v1/v2）保留在 `contexts/medical_qa/fallback/` 中，作为 NL2Cypher 的兜底路径复用。
>
> **新增 `agent` 模式（工具调用 ReAct Agent）**：把 Hybrid 写死的「先双路召回 → 再生成」
> 流水线升级为 LangGraph 的 ReAct 循环，让 LLM 自主决定查不查、查哪个、查几次——
> 简单问题不再强制双路召回，多跳问题也能「先查图谱、再据结果查文献」。

---

## 相关文档

- [DDD 架构分析](docs/DDD架构分析.md) —— 本项目如何落地 DDD 核心思想及其带来的好处
- [项目结构与文件说明](docs/项目结构与文件说明.md) —— 每个文件夹与每个 Python 文件的作用
- [需求文档](docs/需求文档.md) —— 需求规格说明
- [技术文档](docs/技术文档.md) —— 技术实现说明

---

两个数据库使用**不同的数据源**：图谱用 `data/medical.json`（结构化疾病数据），向量库用 `data/pdfs/`（PDF 医学文献），加工方式也不同。

  1. 图数据库（Neo4j） —— 构建脚本 contexts/medical_qa/infrastructure/build_graph.py

  # contexts/medical_qa/infrastructure/build_graph.py
  self.data_path = data_path  # 默认 MEDICAL_DATA_PATH = "data/medical.json"

  它逐行读取 data/medical.json，但把它拆解成结构化的实体 + 关系（read_nodes 方法）：

  - 8 类节点：Disease（疾病）、Drug（药品）、Food（食品）、Symptom（症状）、Check（检查）、Department（科室）、Producer
  （生产商），以及带属性的疾病中心节点
  - 10 类关系：has_symptom（症状）、recommand_drug/command_drug（药品）、no_eat/do_eat/recommand_eat（饮食）、need_check
  （检查）、belongs_to（科室）、acompany_with（并发症）、drugs_of（厂商）等
  - 疾病节点还带上 desc/prevent/cause/cure_way 等文本属性（第 251-264 行）

  2. 向量数据库（Milvus） —— 构建脚本 contexts/medical_qa/infrastructure/vectorstore.py
  # vectorstore.py:40-75
  docs = prepare_documents()   # 读 data/pdfs/ 下的 PDF 医学文献
  它读取 data/pdfs/ 下的 PDF 医学文献，逐页提取文本后按中文标点切片（RecursiveCharacterTextSplitter），
  每个切片带 doc_id/source/page 元数据，用 BGE-M3 嵌入成向量存入 Milvus。
  对比总结：
  ┌──────────┬─────────────────────────────────────────────────┬──────────────────────────────────┐
  │          │                图数据库（Neo4j）                │       向量数据库（Milvus）       │
  ├──────────┼─────────────────────────────────────────────────┼──────────────────────────────────┤
  │ 数据源   │ data/medical.json（结构化疾病数据）             │ data/pdfs/（PDF 医学文献）        │
  ├──────────┼─────────────────────────────────────────────────┼──────────────────────────────────┤
  │ 组织方式 │ 拆成实体节点 + 关系边                           │ 文献切块 → 文本向量              │
  ├──────────┼─────────────────────────────────────────────────┼──────────────────────────────────┤
  │ 用途     │ 结构化关系查询（Cypher）                        │ 语义相似度检索                   │
  ├──────────┼─────────────────────────────────────────────────┼──────────────────────────────────┤
  │ 构建入口 │ contexts/medical_qa/infrastructure/build_graph.py（需手动跑一次） │ vectorstore.py（首次运行自动建） │
  └──────────┴─────────────────────────────────────────────────┴──────────────────────────────────┘

  简单说：图谱用结构化数据建"点和边"，向量库用文献切块建"文本向量"——两个不同数据源、两种表示方式，服务于两条互补的召回
  通路。

注意：
多路召回的核心意义可以归结为三点：互补、查全、容错。结合你这个项目，它其实做了两层多路，各有不同目的。

  1. 互补：不同召回方式擅长不同的问题

  单一路线有各自的盲区，多路合起来才能覆盖更多问题形态：

  ┌────────────────────┬──────────────────────────────────────────────────────┬───────────────────┐
  │      召回通道       │                         擅长                         │      盲区         │
  ├────────────────────┼──────────────────────────────────────────────────────┼───────────────────┤
  │ 向量检索（语义）   │ 模糊、口语化、语义相近的提问，如"嗓子疼还发烧是啥病"      │ 精确关系、多跳推理弱，结果不可解释 │
  ├──────────────────┼───────────────────────────────────────────────────────┼────────────────────────┤
  │ 知识图谱（结构化） │ 精确关系、多跳查询，如"XX病的并发症""该吃什么药"          │ 口语化/同义改写容易查不到     
  └────────────────────┴──────────────────────────────────────────────────────┴─────────────────────┘

  例子：用户问"感冒了能吃什么"，图谱能精确走 Disease -[do_eat]-> Food 这条边给出确切答案；而问"浑身没劲、流鼻涕怎么回事"
  ，图谱很难匹配，但向量检索能靠语义找到"感冒"这条文本。两者合起来，两条路各答一半，LLM 融合后更完整。

  2. 查全（提升召回率）

  单路召回通常只能返回"自己认为最像的 top-N"，很容易漏掉另一路能命中的内容。多路取并集再融合能显著提高"该召回的都召回了"的概率，减少漏检（项目里这层融合发生在 Hybrid 层：RAG 文本 + 图谱事实两路并集，见 hybrid_agent.py:101-116）。

  3. 容错（提升鲁棒性）

  任何一路都可能失败或表现差：

  - 图谱的 NL2Cypher 依赖 LLM 生成 Cypher，可能生成错误 SQL 被校验器拦下（hybrid_agent.py:65-74 里失败就降级为空）
  - 向量检索遇到冷门术语可能召回不相关文本

  多路并行意味着一路挂了另一路还能兜住，系统不会因为单点失败而整体不可用。这在医疗问答场景尤其重要——宁可少答也不能乱答。

  项目里的两层"多路"

  项目其实嵌套了两层多路召回：

  1. 向量库内部（vectorstore.py:24-27）：dense（稠密向量，语义匹配）+ sparse（BM25，关键词字面匹配）双字段建索引；检索默认走 dense 单路 + 相关性阈值过滤；设 `RETRIEVAL_MODE=hybrid` 可切 dense+sparse 双路加权融合。
  2. Hybrid 层（hybrid_agent.py:101-103）：RAG（文本语义）+ 图谱（结构化关系）。
    - 意义：覆盖"语义相似"和"关系精确"两类截然不同的信息需求。

  一句话总结：多路召回是为了让"语义相近"和"关系精确"、"查得到"和"查得准"、"这条挂了那条顶上"同时成立——本质是用冗余换召回
  率，用互补换准确率，用并行换鲁棒性。
---

## 一、项目定位

当前默认的 hybrid 模式是双路并行召回 + 融合生成，不是"先向量、后图谱兜底"。
核心逻辑在 contexts/medical_qa/application/hybrid_agent.py:100-115 的 chat_main：
系统把一次问答拆成「召回 → 生成 → 校验」三个阶段：

```
用户问题 → [双路召回] → [大模型融合生成] → [事实护栏] → 回复
                │
                ├─ 图谱召回（NL2Cypher 生成 Cypher → 查 Neo4j）
                └─ 向量召回（Milvus dense 单路[默认] + 阈值过滤 → 语义检索）
```

相比第一代「问题分类 → 查询解析 → 答案搜索」的纯规则流水线，本版把
**知识图谱降级为一路召回源**，主体切换为 **向量检索 + 大模型生成** 的 Agent 体系。

`hybrid` 是固定双路流水线；新增的 `agent` 模式（`contexts/medical_qa/application/tool_agent.py`）
进一步把它改成**让 LLM 自主决策**的 ReAct 循环：把「文献检索」「图谱查询」包装成两个
工具，LLM 按问题自己决定调不调、调哪个、调几次，多跳问题也能先查图谱再据结果查文献。

---

## 二、总体架构分层

```
┌──────────────────────────────────────────────────────────────┐
│                    接口层 (interfaces)                        │
│      contexts/medical_qa/interfaces/cli.py(命令行) + web.py(Web)          │
│                 (解析 --mode / --cache, 驱动交互循环)           │
└────────────────────────────┬─────────────────────────────────┘
                             │  按模式实例化 Agent
┌────────────────────────────▼─────────────────────────────────┐
│                  应用编排层 (application)                      │
│   hybrid_agent.py   双路融合 + 事实护栏 (默认)                  │
│   rag_agent.py      仅 RAG 召回                                │
│   nl2cypher_agent.py 仅图谱(NL2Cypher + 旧流水线兜底)           │
│   tool_agent.py     工具调用 ReAct Agent（LLM 自主决策）         │
│   tools.py          文献检索 / 图谱查询两个 @tool                │
└────────────────────────────┬─────────────────────────────────┘
                             │  组装领域能力
┌────────────────────────────▼─────────────────────────────────┐
│                      领域层 (domain)                           │
│   domain/graph/      nl2cypher + schemas + prompts + validators│
│   domain/guardrail/  fact_guardrail (事实护栏)                 │
└────────────────────────────┬─────────────────────────────────┘
                             │  通用能力
┌────────────────────────────▼─────────────────────────────────┐
│                 基础设施层 (infrastructure)                    │
│   embeddings.py + vectorstore.py (Milvus)                      │
│   graph.py (Neo4j)   llm.py (DeepSeek)   cache.py (Redis)      │
│   build_graph.py (建图)                                        │
└───────────────────────────────────────────────────────────────┘
```

分层职责：

| 层 | 职责 | 关键文件 |
|----|------|----------|
| interfaces | 对外入口，解析参数、驱动交互循环 | `contexts/medical_qa/interfaces/cli.py` `web.py` |
| application | 组装各领域能力，实现完整问答流程 | `hybrid_agent.py` / `rag_agent.py` / `nl2cypher_agent.py` / `tool_agent.py` / `tools.py` |
| domain | 核心能力：NL2Cypher 图谱、事实护栏 | `domain/graph/` `domain/guardrail/` |
| infrastructure | 与业务无关的通用能力：向量库、嵌入、模型工厂、图适配器、缓存 | `infrastructure/vectorstore.py` `embeddings.py` `llm.py` `graph.py` `cache.py` |
| fallback | 第一代流水线，作为 NL2Cypher 的兜底路径 | `contexts/medical_qa/fallback/` |

---
## 三、目录结构
```
杏林/
├── main.py                    # 统一入口（根目录运行）
├── readme.md                  # 本文档（第二代升级架构）
├── contexts/medical_qa/                   # ★ 新架构包（四层 + fallback 兜底）
│   ├── config.py              #   全局配置（Neo4j / DeepSeek / Milvus / 数据路径）
│   ├── interfaces/            #   接口层：cli.py 命令行 + web.py Web 服务
│   ├── application/           #   应用编排层
│   │   ├── hybrid_agent.py        HybridAgent：双路融合 + 事实护栏（默认）
│   │   ├── rag_agent.py           RAGAgent：RAG 召回 + 生成
│   │   ├── nl2cypher_agent.py     NL2CypherAgent：NL2Cypher + 旧流水线兜底
│   │   ├── tool_agent.py          ToolCallingAgent：工具调用 ReAct Agent（LLM 自主决策）
│   │   └── tools.py               build_tools：文献检索 / 图谱查询两个 @tool
│   ├── domain/                #   领域层
│   │   ├── graph/             #     nl2cypher / schemas / prompts / validators
│   │   ├── guardrail/         #     fact_guardrail.py（事实护栏）
│   │   └── ports.py           #     LLM / GraphStore 端口抽象
│   ├── infrastructure/        #   基础设施层：vectorstore.py + embeddings.py + llm.py + graph.py + build_graph.py + cache.py（Redis）
│   └── fallback/              #   兜底：第一代「规则拼 Cypher」流水线（NL2Cypher 失败时复用）
│       ├── question_classifier_v2.py / question_parser_v2.py / answer_search_v2.py
│       └── robot_qwen.py      #   编排 + Qwen LLM 兜底
├── tests/                     # 独立测试（test_ports / test_tools / test_web / test_redis_cache）
├── data/medical.json          # 医疗原始数据（8808 行，图谱侧数据源）
├── data/pdfs/                 # PDF 医学文献（向量侧数据源）
├── models/bge-m3/             # 本地 BGE-M3 嵌入模型
├── docs/                      # 项目文档
│   ├── 需求文档.md             # 需求规格说明
│   ├── 技术文档.md             # 技术实现说明
│   ├── DDD架构分析.md           # DDD 核心思想体现与收益
│   └── 项目结构与文件说明.md     # 每个文件夹与每个 py 文件的作用
└── dict/                      # 8 类医学词典（疾病/药品/食物/症状/科室/检查/生产商/否定词）
```

---

## 四、核心数据流（一条问题如何被处理）

以默认 `hybrid` 模式为例，入口为 `HybridAgent.chat_main()`：

```
用户: "感冒有什么症状?"

[1] 双路召回
     ├─ 图谱召回 _graph_recall():
     │    NL2Cypher.answer() → LLM 生成 Cypher → 规则+EXPLAIN 校验 → 执行 → 格式化
     │    例: MATCH (d:Disease)-[r:has_symptom]->(s:Symptom) WHERE d.name='感冒' RETURN s.name
     │    失败则降级为空字符串，不阻塞
     └─ 向量召回 RAGAgent.recall():
          Milvus dense 单路检索（默认）+ 阈值过滤 → 拼接成上下文文本
     ↓
[2] 融合生成
     DeepSeek 结合 <graph_facts> 与 <context> 两路信息，生成中文回答
     ↓
[3] 事实护栏 _guard()
     FactGuardrail 核查答案关键陈述是否有据可依，
     无依据的陈述会在答案末尾追加「请谨慎参考」提醒
     ↓
输出最终回答
```

`rag` 模式只走向量召回 + 生成；`nl2cypher` 模式走 NL2Cypher 主路径，
校验失败时回退到 `contexts/medical_qa/fallback/` 旧流水线。

`agent` 模式（`ToolCallingAgent.chat_main()`）则不是固定流水线，而是 ReAct 循环：

```
用户: "感冒有什么症状?"
        ↓
[1] ReAct 循环（LangChain create_agent，底层 LangGraph）
     LLM 自主决策：调用哪些工具、调几次（可多轮往返）
     ├─ search_documents(query, k)      → MilvusVectorStore.search() → 带出处文本
     └─ query_knowledge_graph(question) → NL2Cypher.answer()        → 结构化事实
     （简单问候如"你好"可能一次工具都不调，直接回答）
        ↓
[2] 提取答案 + 拼接工具上下文
     从 messages 历史中过滤 ToolMessage，拼接作为护栏依据
        ↓
[3] 事实护栏 _guard()
     FactGuardrail 核查答案关键陈述是否有据可依；未调工具则 context 为空、自动跳过
        ↓
输出最终回答
```

`agent` 模式补齐了 Hybrid 的两块短板：简单问题不再强制双路召回；多跳问题
（先查图谱、再据图谱结果决定查哪篇文献）由 LLM 自主编排实现。

---

## 五、运行前提

### 1. 环境变量

```bash
# Linux / macOS / Git Bash
export DEEPSEEK_API_KEY="sk-xxxxxxxx"

# Windows CMD
set DEEPSEEK_API_KEY=sk-xxxxxxxx

# Windows PowerShell
$env:DEEPSEEK_API_KEY="sk-xxxxxxxx"
```

> `DEEPSEEK_API_KEY` 用于 NL2Cypher 与 RAG 生成（见 `contexts/medical_qa/config.py` 的
> `NL2CYPHER_LLM_CONFIG` / `RAG_LLM_CONFIG`）。
> 走 `nl2cypher` 模式回退到旧流水线（Qwen 兜底）时，另需 `OPENAI_API_KEY`
> （对应 `contexts/medical_qa/config.py` 的 `AI_API_CONFIG`，阿里云 DashScope qwen-plus）。

### 2. 依赖安装

核心依赖：`langchain` 全家桶（`langchain-core` / `langchain-openai` /
`langchain-huggingface` / `langchain-milvus`）、`langgraph`（agent 模式用）、
`openai`、`neo4j`、`pydantic`、`sentence-transformers`、`pymilvus`、`milvus-lite`。

按需安装：

```bash
# RAG / hybrid 模式（Milvus 向量库，含本地嵌入式 Milvus）
pip install pymilvus langchain_milvus milvus-lite sentence-transformers

# agent 模式（工具调用 ReAct Agent）
pip install langgraph

# Web 入口（FastAPI）
pip install fastapi uvicorn

# --cache 缓存（可选）
pip install redis
```

### 3. 服务与数据
  - **Neo4j**：需已启动，`contexts/medical_qa/config.py` 中 `NEO4J_CONFIG` 指向
    `neo4j://127.0.0.1:7687`，库名 `medical`。
  - **向量索引（Milvus Lite）**：嵌入式本地文件，无需独立服务。首次运行 RAG 会
    自动从 `data/pdfs/` 下的 PDF 医学文献构建到 `./milvus_agent.db`；也可手动构建：
    `python -m contexts.medical_qa.infrastructure.vectorstore`。
  - **Redis**（可选）：仅 `--cache` 时需要，默认 `127.0.0.1:6379`。
---

## 六、使用方式

在项目根目录运行统一入口 `main.py`：

```bash
python main.py                       # 默认 hybrid 双路融合
python main.py --mode rag            # 仅 RAG 召回
python main.py --mode nl2cypher      # 仅 NL2Cypher 图谱
python main.py --mode agent          # 工具调用 ReAct Agent（LLM 自主决策）
python main.py --cache               # 叠加 Redis 缓存（需 redis 服务）
python main.py --mode rag --cache    # 组合使用
```

### 各模式说明

| 模式 | 说明 | 运行前提 |
|------|------|----------|
| `hybrid`（默认） | RAG + 图谱双路召回 → DeepSeek 融合生成 → 事实护栏 | DeepSeek + Neo4j + Milvus |
| `rag` | Milvus dense 单路召回（默认，可切 hybrid 双路）+ 阈值过滤 → DeepSeek 生成 | DeepSeek + Milvus |
| `nl2cypher` | LLM 生成 Cypher → 规则+EXPLAIN 校验 → 执行；失败回退旧流水线 | DeepSeek + Neo4j |
| `agent` | LLM 自主决策调工具（文献/图谱）→ ReAct 循环 → 事实护栏 | DeepSeek + Neo4j + Milvus + langgraph |
| `--cache` | Redis 缓存包裹问答结果（MD5 键、防击穿/穿透/雪崩） | redis 服务 |

### Web 入口

启动 FastAPI 服务（默认 `hybrid` 模式，监听 `127.0.0.1:8000`）：

```bash
python -m contexts.medical_qa.interfaces.web                      # 默认 hybrid
python -m contexts.medical_qa.interfaces.web --mode rag           # 仅 RAG
python -m contexts.medical_qa.interfaces.web --mode agent         # 工具调用 ReAct Agent
python -m contexts.medical_qa.interfaces.web --cache              # 叠加 Redis 缓存
python -m contexts.medical_qa.interfaces.web --host 0.0.0.0 --port 8000
```

端点：

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/v1/chat` | 问答：请求 `{"question": "..."}` → 响应 `{"answer": "...", "mode": "...", "error": null}` |
| GET | `/health` | 健康检查 → `{"status": "ok", "mode": "..."}` |

启动后访问 `http://127.0.0.1:8000/docs` 可查看自动生成的接口文档。

```bash
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "感冒有什么症状?"}'
```

> Web 入口复用与命令行相同的 Agent（`contexts/medical_qa/interfaces/cli.py` 的 `_build_agent`），
> 服务启动时初始化一次、请求只调用 `chat_main()`。

### 独立测试

```bash
python -m tests.test_tools           # 工具层独立测试（mock Milvus/Neo4j，无需外部服务）
python -m tests.test_redis_cache     # Redis 缓存层独立测试（需 redis 服务）
python -m tests.test_web             # Web 端点独立测试（无需外部服务）
```

---

## 七、核心模块详述

| 模块 | 作用 |
|------|------|
| `contexts/medical_qa/interfaces/cli.py` | 统一命令行入口，解析 `--mode` / `--cache`，驱动交互循环 |
| `contexts/medical_qa/interfaces/web.py` | FastAPI Web 入口：`POST /v1/chat` + `GET /health`，复用 `_build_agent` |
| `contexts/medical_qa/infrastructure/llm.py` | `create_llm(temperature)`：DeepSeek 对话模型工厂（OpenAI 兼容接口） |
| `contexts/medical_qa/infrastructure/cache.py` | `RedisClientWrapper` + 全局 `redis_manager`：MD5 键、单例连接池、分布式锁、TTL 抖动、负缓存 |
| `contexts/medical_qa/infrastructure/embeddings.py` | `create_embeddings()`：BGE-M3 本地向量化（本地路径 `models/bge-m3`） |
| `contexts/medical_qa/infrastructure/vectorstore.py` | `MilvusVectorStore`（dense+sparse 双字段建索引、默认 dense 单路检索 + 阈值过滤，可切 hybrid 双路）、`prepare_documents()` |
| `contexts/medical_qa/domain/graph/nl2cypher.py` | `NL2Cypher`：生成 → 校验 → 执行 → 格式化全流程 |
| `contexts/medical_qa/domain/graph/schemas.py` | 图谱 schema（7 节点 + 9 关系），约束 LLM 只生成合法 Cypher |
| `contexts/medical_qa/domain/graph/prompts.py` | NL2Cypher 提示词模板 |
| `contexts/medical_qa/domain/graph/validators.py` | 两层校验：`RuleBasedValidator`（注入/破坏性拦截）+ `CypherValidator`（EXPLAIN 执行计划） |
| `contexts/medical_qa/domain/guardrail/fact_guardrail.py` | `FactGuardrail`：核查答案关键陈述是否有据可依，失败降级放行 |
| `contexts/medical_qa/application/rag_agent.py` | `RAGAgent`：召回 + 生成 |
| `contexts/medical_qa/application/nl2cypher_agent.py` | `NL2CypherAgent`：NL2Cypher 主路径 + 旧流水线兜底 |
| `contexts/medical_qa/application/hybrid_agent.py` | `HybridAgent`：双路融合 + 事实护栏（推荐） |
| `contexts/medical_qa/application/tools.py` | `build_tools(store, nl2cypher)`：把文献检索 / 图谱查询包装成两个 `@tool` |
| `contexts/medical_qa/application/tool_agent.py` | `ToolCallingAgent`：LangChain `create_agent`（底层 LangGraph）ReAct 循环 + 事实护栏 |

### 工具调用 Agent（agent 模式）

`ToolCallingAgent` 把 Hybrid 的固定流水线升级为 LLM 自主决策的 ReAct 循环，核心由
LangChain 的 `create_agent(llm, tools, system_prompt)` 构建（底层 LangGraph）：

- **两个工具**（`application/tools.py`）：
  - `search_documents(query, k)` → `MilvusVectorStore.search()`，返回带
    `【来源: xxx.pdf 第N页】` 的可读文本；
  - `query_knowledge_graph(question)` → `NL2Cypher.answer()`，返回结构化事实，
    失败时附「原因」摘要。
- **系统提示词红线**：「优先依据工具返回信息回答；工具无结果或不可用时如实说明，
  不要编造」。
- **护栏上下文收集**：从 ReAct 的 `messages` 历史中过滤 `ToolMessage` 拼接为上下文，
  喂给 `FactGuardrail.check()`；若全程未调工具（如纯问候），上下文为空，护栏自动跳过。
- **较低温度**：`create_llm(temperature=0.2)`，减少乱调工具的幻觉。
- 两个工具内部均 `try/except` 降级为友好文本（"检索暂时不可用" / "图谱查询暂时不可用"），
  不抛异常崩溃。

`agent` 模式默认未设为默认，仍以 `hybrid` 为主（先并跑、可回滚）；验证稳定后可把
`--mode` 的 `default` 从 `hybrid` 改为 `agent`。

### NL2Cypher 校验机制

`NL2Cypher.answer()` 生成 Cypher 后经两层校验才执行：

1. **规则校验**（`RuleBasedValidator`）：拦截 `DROP`/`DELETE`/`SET`/`CREATE` 等
   破坏性关键字，要求以读查询开头、MATCH 必须含 RETURN，并校验节点/关系标签
   必须在 schema 内。
2. **EXPLAIN 校验**（`CypherValidator`）：连接 Neo4j 跑 `EXPLAIN`，只校验执行
   计划、不实际执行，杜绝注入与误写。

### 事实护栏

`FactGuardrail` 在答案输出前，用 LLM 核查答案中的关键医学陈述（疾病、症状、
病因、治疗、药品、科室、检查等）是否能在参考上下文中找到依据。返回
`{grounded, unsupported, reason}`；无依据时在答案末尾追加「请谨慎参考」提醒。
核查失败或解析异常时**降级放行**，不阻塞主流程。

### Redis 缓存（生产级）

`redis_manager.get_or_compute(question, compute_func)` 解决四大生产问题：

| 问题 | 方案 |
|------|------|
| 大 Key | 每个问题用 MD5 生成独立 key |
| 连接池每次新建 | 类变量单例连接池，全局共享 |
| 缓存击穿 | 分布式互斥锁（SET NX EX + Lua 原子释放） |
| 缓存雪崩 | TTL 随机抖动 ±10% |
| 缓存穿透 | 空结果负缓存 60s（`<EMPTY>` 占位符） |

Redis 不可用时自动降级为直接计算，缓存只做优化、不做硬依赖。

---

## 八、配置文件（contexts/medical_qa/config.py）

| 配置项 | 说明 |
|--------|------|
| `NEO4J_CONFIG` | Neo4j 连接（`neo4j://127.0.0.1:7687`，库 `medical`） |
| `NL2CYPHER_LLM_CONFIG` | NL2Cypher 用 LLM（默认 DeepSeek，`deepseek-chat`） |
| `RAG_LLM_CONFIG` | RAG 生成用 LLM（与 NL2Cypher 同源 DeepSeek，温度更高） |
| `AI_API_CONFIG` | 旧流水线 Qwen 兜底用（DashScope `qwen-plus`） |
| `EMBEDDING_MODEL` | 嵌入模型本地路径 `models/bge-m3`（离线加载） |
| `MILVUS_CONFIG` | 向量库路径 `./milvus_agent.db`（Milvus Lite） |
| `MEDICAL_DATA_PATH` | 图谱数据源 `data/medical.json` |
| `PDF_DATA_DIR` | RAG 文献数据源 `data/pdfs/` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 文献切片参数（字符数） |

---

## 九、与第一代（fallback）的关系

- 第一代「规则拼 Cypher」三段式流水线完整保留在 `contexts/medical_qa/fallback/` 中，作为
  `NL2CypherAgent` 的**兜底路径**被复用（`nl2cypher_agent.py` 中 `xing_lin()`）。
- 知识图谱从「唯一数据源」降级为「按需增强的一路召回」，主体切换为
  **向量检索 + 大模型生成 + Redis 缓存** 的 Agent 体系。
- 旧一代的 `app.py`（Flask Web）与 `chatbot.py`（命令行）源码已删除，相关入口
  已被 `contexts/medical_qa/interfaces/cli.py`（命令行）与 `web.py`（Web 服务）统一取代。

---

## 十、架构选型：MVC 还是 DDD？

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
2. **真正的复杂度全在领域层**：`nl2cypher.py` 的「生成 → 校验 → 执行 → 格式化」、`validators.py` 的破坏性关键字拦截、`fact_guardrail.py` 的事实核查、`vectorstore.py` 的 dense 单路检索 + 阈值过滤。如果硬套 MVC，这些逻辑会无处安放——要么塞进 Controller（上帝控制器）、要么塞进贫血 Model、要么堆进巨大 Service，导致业务规则散落、难测试、难复用。
3. **三个外部依赖需要隔离**：Neo4j + Milvus + DeepSeek。端口-适配器能把这些关进基础设施层，领域层一行 SDK 都不碰。MVC 没有依赖倒置机制，容易到处 `import openai`/`neo4j`，换供应商要改一堆文件。

### 为什么 DDD（战术层面）对，但完整 DDD 又过度

**对的部分**：复杂度确实是「领域性」的——检索医学文献、自然语言安全转 Cypher、判断答案是否违背医学事实，这些是医学问答领域的专业知识，值得用 DDD 的分层 + 依赖倒置来保护（可测试性已被 `tests/test_ports.py` 证明）。

**过度的部分**：它**不需要**聚合、实体、领域事件——纯查询系统，没有状态变化、业务不变量、写操作副作用链。上完整 DDD 战术模式就是拿写系统的工具做读系统的事。

### 一句话判断标准

> **复杂度在展示层 → MVC；复杂度在业务/领域规则 → DDD；纯读无状态的查询系统 → 分层 + 端口适配器（现状）。**

这个项目属于第三种。真要往完整 DDD 走，得先出现「有状态变化 + 有业务不变量」的写功能（用户、问诊记录、随访等）——那时再新建限界上下文，独立引入实体/聚合/领域事件即可，现有查询侧不用动。**维持现状是对的，不要退回到 MVC，也不要急着上完整 DDD。**


## 思考 那外面的  milvus_agent.db 和 bge-m3 不算在分层架构中吗？
    不算，因为它们不是「代码模块」，而是「数据 / 模型资源」。你那张图描述的是代码的分层（模块间的依赖方向），而
  milvus_agent.db、models/bge-m3、data/pdfs、data/medical.json 都是运行期读写的数据资产，属于另一条维度。
   从 config.py 就能看出它们各自的归属，分别被领域层与基础设施层消费：

  ┌───────────────────┬─────────────────────────────────┬──────────────────────────┬───────────────────┐
  │       资源        │              类型                │        被哪层消费        │     对应代码      │
  ├───────────────────┼─────────────────────────────────┼──────────────────────────┼───────────────────┤
  │ models/bge-m3     │ 模型权重（BGE-M3）               │ infrastructure/embeddings │ EMBEDDING_MODEL  │
  ├───────────────────┼─────────────────────────────────┼──────────────────────────┼───────────────────┤
  │ milvus_agent.db   │ 向量库持久化文件（Milvus Lite）  │ infrastructure/vectorstore │ MILVUS_CONFIG.uri │
  ├───────────────────┼─────────────────────────────────┼──────────────────────────┼───────────────────┤
  │ data/pdfs         │ 原始语料（医学文献）             │ infrastructure/vectorstore │ PDF_DATA_DIR     │
  ├───────────────────┼─────────────────────────────────┼──────────────────────────┼───────────────────┤
  │ data/medical.json │ 图谱源数据                      │ infrastructure/build_graph │ MEDICAL_DATA_PATH │
  ├───────────────────┼─────────────────────────────────┼──────────────────────────┼───────────────────┤
  │ Neo4j（外部服务）  │ 图数据库                         │ domain/graph             │ NEO4J_CONFIG      │
  └───────────────────┴─────────────────────────────────┴──────────────────────────┴───────────────────┘

   所以更完整的视角应该是：代码分层之外，再加一层**「数据 / 资源层」**垫底，由领域层/基础设施层去读写它：

  接口层 (interfaces)
     ↓
  应用编排层 (application)
     ↓
  领域层 (domain)
     ↓
  基础设施层 (infrastructure) ──┐
                               │ 读写
                               ↓
                数据/资源层：models/bge-m3、milvus_agent.db、
                data/pdfs、data/medical.json、Neo4j

  换句话说：

  - 分层架构图 = 代码的组织方式（4 层：interfaces → application → domain → infrastructure）
  - milvus_agent.db / bge-m3 = 代码之外的数据资产，是基础设施层「读/写」的对象，不参与分层，但归属于基础设施层
  （vectorstore/embeddings）所有。

  一个判断标准：能被 import 的是模块（进分层图），只能被读写/加载的不是模块（是资源）。.db、模型权重、PDF、JSON
  这些显然都属于后者。

## 那以后的开发中  就按照这个项目的分层架构设计可以吗
可以，这套是标准的分层（Layered）/ Clean 架构变体，方向清晰、边界合理，作为后续开发的默认模板完全够用。但「以后都
  按它设计」要配上几条硬规则，否则分层会慢慢腐化。我的建议：

  一句话结论

  ✅ 可以当默认模板；但分层是手段不是目的，要按复杂度取舍，并守住依赖方向。

  必须守住的 3 条边界

  1. 依赖方向只能自上而下，禁止反向 import
  interfaces → application → domain → infrastructure
  - domain 永远不能 import application 或 interfaces
  - application 不能 import interfaces
  - 谁违反谁就是分层腐化的开始，review 时重点盯这一条。

  2. 「编排」进 application，「能力」进 domain，别混
  - hybrid_agent 干的是编排（RAG 先还是图谱先、怎么融合、旧流水线兜底）→ 放 application ✅
  - 真正的检索、NL2Cypher、护栏是领域能力 → 放 domain ✅
  - 哪天你想在 domain 里写「先查图谱再查向量」这种 if-else 流程，就是在往 domain 塞编排，要拉回 application。

  3. 数据/资源归领域层所有，别让上层直接碰
  - milvus_agent.db、bge-m3 由 infrastructure/vectorstore、embeddings 读写；medical.json 由 infrastructure/build_graph 读写
  - interfaces 层绝对不能直接 open 这些文件

  当前项目里两个已知隐患（以后要改）

  1. config.py 全局 + 相对路径：现在到处 from contexts.medical_qa import config，且路径相对
  CWD。规模大了会很难测、难迁移。建议后续改成配置注入（构造时传配置对象），而不是全局 import。
  2. 向量库未抽端口抽象：vectorstore.py 仍是具体类，应用层直接 import 使用（不像 LLM/GraphStore 那样有端口）。
  真要「换 Milvus → 别的向量库」时得改应用层。但现在不用急着抽象接口——等真出现第二个实现再抽 Port/Adapter，
  避免过度设计。

  什么时候别套这套

  - 一次性脚本、几十行的小工具、纯离线批处理 → 别硬套 4 层，纯属负担
  - 判断标准：有没有「编排」和「多数据源」需要隔离。有 → 用这套；没有 → 单文件即可


##  这四层  为什么要起这些名字 比如 domain?
这些名字不是随便起的，主要来自 DDD（领域驱动设计，Eric Evans 2003） 和 Clean Architecture（Uncle Bob）
  这两派，是业界约定俗成的术语。逐层拆：

  domain（领域层）—— 你最关心的这个

  "Domain" = 领域 = 你要解决的那个「业务/专业问题本身」，与技术无关。

  - 这个项目里，领域就是「医学问答」：怎么检索医学文献、怎么把自然语言转成图谱查询、怎么判断答案是否违背医学事实——这
  些是领域知识，而不是"怎么写 HTTP 接口""怎么调 Redis"这种技术活。
  - 为什么叫 domain 不叫「业务层(business)」？因为 DDD
  强调：领域逻辑是系统的心脏，应该独立于任何框架、数据库、UI而存在，可以被纯代码测试。换个 Web
  框架、换个向量库，领域层代码一行都不用改。

  ▎ 一句话：domain = 「去掉所有技术外壳后，剩下的专业逻辑」。

  另外三层

  interfaces（接口层）
  - 又叫 presentation / delivery / adapter。
  - 因为它是系统对外的「接口/入口」：CLI 命令行、Web 页面。外界通过它跟系统打交道。

  application（应用编排层）
  - 又叫 use case / application service。
  - 因为它负责「组织一次完整用例」：比如"用户问一句 → 先查图谱 → 再查向量 → 融合 → 过护栏 →
  返回"。它是导演，只调度，不自己下场算。

  infrastructure（基础设施层）
  - 因为它是通用技术底座：LLM 客户端、缓存、数据库驱动。这些不含业务含义，任何项目都能复用。

  对照表：同一套思想，不同流派的叫法

  ┌────────────────┬────────────────┬──────────────────────┬────────────────────┐
  │   你这个项目   │      DDD       │  Clean Architecture  │ Hexagonal(六边形)  │
  ├────────────────┼────────────────┼──────────────────────┼────────────────────┤
  │ interfaces     │ interface      │ interface adapters   │ adapters(适配器)   │
  ├────────────────┼────────────────┼──────────────────────┼────────────────────┤
  │ application    │ application    │ use cases            │ ports(端口) 的编排 │
  ├────────────────┼────────────────┼──────────────────────┼────────────────────┤
  │ domain         │ domain         │ entities + use cases │ domain(核心)       │
  ├────────────────┼────────────────┼──────────────────────┼────────────────────┤
  │ infrastructure │ infrastructure │ frameworks & drivers │ 外圈技术实现       │
  └────────────────┴────────────────┴──────────────────────┴────────────────────┘

  所以你会看到：名字只是「约定」，本质是同一件事——把「专业逻辑(domain)」和「技术细节(infrastructure)」隔开，中间用
  application 编排、interfaces 对外。

  为什么值得这样命名

  关键不在于「domain 这个词好听」，而在于它逼你回答一个设计问题：

  ▎ 这一坨代码，是「医学问答的专业知识」，还是「技术实现细节」？

  分得清，代码就能各归其位；分不清，分层图再漂亮也会腐化。名字就是用来时刻提醒你这条边界的。



## 启动方式

项目启动分三步：**准备环境 → 启动依赖服务 → 跑入口**。

> ⚠️ 必须在项目根目录 `D:\projects\项目阶段\杏林\` 下运行，因为 `config.py` 里的路径
> （`./milvus_agent.db`、`models/bge-m3`、`data/pdfs`）都是相对 CWD 的。

### 第 1 步：准备 Python 环境

用已装好依赖的 conda 环境（依赖齐全的是 `myenv`）：

```bash
conda activate myenv
```

设置 DeepSeek 密钥（`config.py` 从环境变量读取，必设）：

```bash
# Git Bash / Linux
export DEEPSEEK_API_KEY="sk-xxxxxxxx"

# Windows CMD
set DEEPSEEK_API_KEY=sk-xxxxxxxx

# Windows PowerShell
$env:DEEPSEEK_API_KEY="sk-xxxxxxxx"
```

### 第 2 步：启动依赖服务

| 依赖 | 说明 | 哪些模式需要 |
|------|------|-------------|
| Neo4j | `neo4j://127.0.0.1:7687`，库 `medical`，账号 `neo4j/12345678` | 图谱类：hybrid / nl2cypher / agent |
| Milvus Lite | 嵌入式本地文件，无需独立服务；首次运行自动从 `data/pdfs/` 建索引 | 向量类：hybrid / rag / agent |
| 嵌入模型 | 本地 `models/bge-m3`，离线加载 | 向量类：hybrid / rag / agent |
| Redis | 仅 `--cache` 需要，`127.0.0.1:6379` | 可选 |

### 第 3 步：跑入口

**方式一：控制台交互问答**

```bash
cd "D:/projects/项目阶段/杏林"

python main.py                    # 默认 hybrid 双路融合
python main.py --mode rag         # 仅 RAG 召回
python main.py --mode nl2cypher   # 仅图谱
python main.py --mode agent      # 工具调用 ReAct Agent
python main.py --cache            # 叠加 Redis 缓存
```

进入后是 `用户:` 输入循环，输入问题回车出答案，输 `Q` 退出。

**方式二：接口方式（Web API）**

```bash
# 模块方式（可带 mode/port/cache 参数）
python -m contexts.medical_qa.interfaces.web --mode hybrid --port 8000

# 或 uvicorn 直接启动（默认 hybrid、不缓存）
uvicorn contexts.medical_qa.interfaces.web:app --host 0.0.0.0 --port 8000
```

启动后访问 `http://127.0.0.1:8000/docs` 查看接口文档，或直接调用：

```bash
# 健康检查
curl http://127.0.0.1:8000/health
# → {"status":"ok","mode":"hybrid"}

# 问答
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "感冒有什么症状?"}'
# → {"answer":"...","mode":"hybrid","error":null}
```

### 各模式说明

| 模式 | 走什么路径 | 外部依赖 |
|------|-----------|---------|
| `hybrid`（默认） | 图谱召回 + 向量召回 → 融合生成 → 事实护栏 | Neo4j + Milvus + DeepSeek |
| `rag` | 仅向量召回 + 生成 | Milvus + DeepSeek（**不需 Neo4j**） |
| `nl2cypher` | NL2Cypher 主路径，失败回退旧流水线 | Neo4j + DeepSeek |
| `agent` | 文献检索/图谱查询包装成工具，LLM 自主调用 | Neo4j + Milvus + DeepSeek + langgraph |

> 起步建议：Neo4j 未启动时先用 `python main.py --mode rag` 验证向量链路；
> 图谱相关模式需先确认 Neo4j 服务在线。

### 首次运行注意

- **向量库**：首次跑 hybrid/rag/agent 模式时，若检测不到 `./milvus_agent.db`，会自动从 `data/pdfs/` 的 PDF
  文献构建索引（较慢）；也可手动 `python -m contexts.medical_qa.infrastructure.vectorstore`。
- **agent 模式**：额外依赖 `langgraph`（myenv 已装）。
