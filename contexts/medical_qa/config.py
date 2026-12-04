# 这里连接的是服务器实例  连接后 后续的代码就可以操作数据库了（比如操作 test数据库）
import os

NEO4J_CONFIG = {
    "uri": "neo4j://127.0.0.1:7687",  # 实例的地址
    "auth": ("neo4j", "12345678"),  # 认证信息（实例的用户名和密码）
    "database": "xinglin",  # 实例中的数据库
    "encrypted": False,  # 传输是否加密（学习的时候可以设置为 false）
}
# AI API配置
api_key = os.getenv("DEEPSEEK_API_KEY")
api_base = os.getenv("DEEPSEEK_API_BASE")

AI_API_CONFIG = {
    "api_key": api_key,
    "base_url": api_base,
    "model": "deepseek-chat",
}


# NL2Cypher 用的 LLM 配置（OpenAI 兼容接口，默认 DeepSeek）
# 可改成任意 OpenAI 兼容服务：只需换 api_key / base_url / model
NL2CYPHER_LLM_CONFIG = {
    "api_key": os.environ.get("DEEPSEEK_API_KEY"),
    "base_url": "https://api.deepseek.com/v1",
    "model": "deepseek-chat",
}

# RAG 生成用 LLM（与 NL2Cypher 同源 DeepSeek，但生成温度更高）
RAG_LLM_CONFIG = {
    "api_key": os.environ.get("DEEPSEEK_API_KEY"),
    "base_url": "https://api.deepseek.com/v1",
    "model": "deepseek-chat",
}

# 嵌入模型（BGE-M3，本地路径；首次需先下载到 models/bge-m3，之后离线加载，不再联网）
# EMBEDDING_MODEL = "models/bge-m3"
EMBEDDING_MODEL = r"D:\projects\项目阶段\杏林\models\bge-m3"

# 向量库配置（Milvus Lite：嵌入式本地文件，无需独立 Milvus 服务）
MILVUS_CONFIG = {
    "uri": r"D:\projects\项目阶段\杏林\milvus_agent.db",
}

# 检索模式开关：dense = 单路（仅稠密向量，默认），hybrid = 双路（稠密 + 稀疏 BM25 加权融合）
# 通过环境变量 MEDICAL_QA_RETRIEVAL_MODE 随时切换，无需改代码、无需重建索引
# RETRIEVAL_MODE = os.environ.get("MEDICAL_QA_RETRIEVAL_MODE", "dense").strip().lower()
RETRIEVAL_MODE = os.environ.get("MEDICAL_QA_RETRIEVAL_MODE", "hybrid").strip().lower()

# 双路加权融合权重（仅 RETRIEVAL_MODE=hybrid 时生效）：[dense 权重, sparse 权重]
HYBRID_WEIGHTS = [0.7, 0.3]
from pathlib import Path

# 医学文献目录
# 医学文献目录（用于构建 RAG 向量索引，PDF 切片）
PDF_DATA_DIR = Path(r"D:\projects\项目阶段\杏林\data\pdfs")

# 文献切片参数（按字符数）
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

# 医疗数据源（用于构建知识图谱，图谱侧仍用此数据）
MEDICAL_DATA_PATH = "data/medical.json"
