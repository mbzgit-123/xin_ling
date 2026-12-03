# -*- coding: utf-8 -*-
"""接口层：统一命令行入口。

用法（在项目根目录运行）：
    python main.py                    # 默认 hybrid 双路融合
    python main.py --mode rag         # 仅 RAG 召回
    python main.py --mode nl2cypher   # 仅 NL2Cypher 图谱
    python main.py --mode agent       # 工具调用 ReAct Agent
    python main.py --cache            # 用 Redis 缓存包裹问答结果
"""

import argparse


def _build_agent(mode: str):
    """按模式延迟导入并实例化对应 Agent（避免加载用不到的重量级依赖）。"""
    if mode == "hybrid":
        from contexts.medical_qa.application.hybrid_agent import HybridAgent

        return HybridAgent()  # 专门负责双路召回的 agent
    if mode == "rag":
        from contexts.medical_qa.application.rag_agent import RAGAgent

        return RAGAgent()  # 专门负责 RAG 召回的 agent
    if mode == "nl2cypher":
        from contexts.medical_qa.application.nl2cypher_agent import NL2CypherAgent

        return NL2CypherAgent()  # 专门负责 NL2Cypher 图谱的 agent
    if mode == "agent":
        from contexts.medical_qa.application.tool_agent import ToolCallingAgent

        return ToolCallingAgent()
    raise ValueError(f"未知模式: {mode}")


def main(argv=None):
    # 添加运行参数 选择模式的
    parser = argparse.ArgumentParser(description="杏林大健康 AI 问答系统")
    # 表示在启动的时候  可以传递参数
    parser.add_argument(
        "--mode",
        choices=["hybrid", "rag", "nl2cypher", "agent"],  # 参数的可选项
        default="hybrid",  # 默认模式
        # default="agent",  # 默认模式
        help="问答模式：hybrid=双路融合(默认) / rag=RAG召回 / nl2cypher=图谱 / agent=工具调用",
    )
    # 添加运行参数 配置 缓存的  现在没有缓存  不管
    parser.add_argument(
        "--cache",
        action="store_true",
        help="用 Redis 缓存包裹问答结果（需 redis 服务）",
    )
    args = parser.parse_args(argv)
    # 构建问答机器人
    bot = _build_agent(args.mode)

    # 可选缓存：仅在开启时导入，避免未装 redis 时影响其他模式
    cache_manager = None
    if args.cache:
        from contexts.medical_qa.infrastructure.cache import redis_manager

        cache_manager = redis_manager
    print(f"\n===== 欢迎使用杏林医疗 AI 问答系统（{args.mode} 模式）=====")
    print("输入 Q 或 q 退出系统\n")

    while True:
        question = input("用户:")
        if question == "Q" or question == "q":
            print("感谢您的使用，再见！")
            break
        if cache_manager:
            answer = cache_manager.get_or_compute(
                question, lambda: bot.chat_main(question)
            )
        else:
            answer = bot.chat_main(question)
        print("AI 杏林:", answer)
        print()


if __name__ == "__main__":
    main()
