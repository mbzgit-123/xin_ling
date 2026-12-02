# -*- coding: utf-8 -*-
"""接口层：FastAPI Web 入口。

用法（在项目根目录运行）：
    python -m contexts.medical_qa.interfaces.web                    # 默认 hybrid 双路融合
    python -m contexts.medical_qa.interfaces.web --mode rag         # 仅 RAG
    python -m contexts.medical_qa.interfaces.web --mode nl2cypher   # 仅图谱
    python -m contexts.medical_qa.interfaces.web --mode agent       # 工具调用 ReAct Agent
    python -m contexts.medical_qa.interfaces.web --cache            # 叠加 Redis 缓存
    python -m contexts.medical_qa.interfaces.web --host 0.0.0.0 --port 8000

也可直接用 uvicorn 启动（此时 mode 默认 hybrid、不启用缓存）：
    uvicorn contexts.medical_qa.interfaces.web:app --host 0.0.0.0 --port 8000

端点：
    GET  /health    健康检查
    POST /v1/chat   问答：{"question": "..."} → {"answer": "...", "mode": "...", "error": null}
"""
import argparse
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from contexts.medical_qa.interfaces.cli import _build_agent

# ---- 模块级配置：main() 里通过 argparse 填充；直接 uvicorn 启动时用默认值 ----
_mode = "hybrid"
_use_cache = False

# ---- 全局实例：lifespan 启动时初始化一次，请求只调用 chat_main ----
_agent = None
_cache_manager = None


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    mode: str
    error: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent, _cache_manager
    print(f"\n正在初始化「{_mode}」模式 Agent（首次启动较慢）......")
    _agent = _build_agent(_mode)

    if _use_cache:
        from contexts.medical_qa.infrastructure.cache import redis_manager

        _cache_manager = redis_manager
        print("已启用 Redis 缓存")

    print("Web 服务已就绪：POST /v1/chat   GET /health\n")
    yield
    # 关闭清理：NL2Cypher 内部持有 Neo4j driver，需显式关闭
    nl2cypher = getattr(_agent, "nl2cypher", None)
    if nl2cypher is not None and hasattr(nl2cypher, "close"):
        nl2cypher.close()


app = FastAPI(title="杏林医疗 AI 问答系统", version="2.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "mode": _mode}


@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        if _cache_manager is not None:
            answer = _cache_manager.get_or_compute(
                req.question, lambda: _agent.chat_main(req.question)
            )
        else:
            answer = _agent.chat_main(req.question)
        return ChatResponse(answer=answer, mode=_mode)
    except Exception as e:  # noqa: BLE001 —— 兜底返回错误信息，避免 500 让前端解析复杂
        return ChatResponse(answer="", mode=_mode, error=str(e))


def main(argv=None):
    global _mode, _use_cache
    parser = argparse.ArgumentParser(description="杏林医疗 AI 问答系统（Web 版）")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "rag", "nl2cypher", "agent"],
        default="hybrid",
        help="问答模式：hybrid=双路融合(默认) / rag=RAG召回 / nl2cypher=图谱 / agent=工具调用",
    )
    parser.add_argument(
        "--cache", action="store_true", help="用 Redis 缓存包裹问答结果（需 redis 服务）"
    )
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    args = parser.parse_args(argv)

    _mode = args.mode
    _use_cache = args.cache

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
