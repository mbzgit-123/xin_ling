# -*- coding: utf-8 -*-
"""杏林医疗 AI 问答系统（升级版）统一入口。

在项目根目录运行：
    python main.py --mode hybrid   # 双路融合（默认）
    python main.py --mode rag      # 仅 RAG
    python main.py --mode nl2cypher# 仅图谱
    python main.py --mode agent    # 工具调用 ReAct Agent
    python main.py --cache         # 叠加 Redis 缓存
"""

# 国内可用的 HuggingFace 镜像
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 推荐
from contexts.medical_qa.interfaces.cli import main

print("HF_ENDPOINT:", os.environ.get("HF_ENDPOINT"))
print("HF_HOME:", os.environ.get("HF_HOME"))
print("PYTHONPATH:", os.environ.get("PYTHONPATH"))
if __name__ == "__main__":
    main()
