# -*- coding: utf-8 -*-
"""
向量库操作：Milvus（dense 稠密向量 + BM25 稀疏向量）。
- MilvusVectorStore 类：dense(IP/FLAT) + sparse(BM25/SPARSE_INVERTED_INDEX) 双字段
- prepare_documents：读取 PDF 医学文献 -> 切片 -> 转成带 doc_id/source/page 的 Document
- 检索默认用 dense 单路（IP 内积 = 余弦相似度）打分，可按阈值过滤无关结果；
  设 RETRIEVAL_MODE=hybrid 可切换为 dense + sparse 双路加权融合（BM25 关键词匹配）
  用法：  python -m contexts.medical_qa.infrastructure.vectorstore    # 一次性构建索引（PDF 文献 -> Milvus Lite）
"""

import os
import uuid
from typing import List, Tuple

# lanchain 用来表示一个文档的对象 page_content
from langchain_core.documents import Document

# 可能需要用到关键字检索  BM25（稀疏检索）
from langchain_milvus import Milvus, BM25BuiltInFunction

# RecursiveCharacterTextSplitter 递归切片
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pdfplumber
import pymupdf

from contexts.medical_qa.config import (
    CHUNK_OVERLAP,  # 切分文本时，重叠的字符数
    CHUNK_SIZE,  # 切分文本时，切分后的文本块大小
    HYBRID_WEIGHTS,  # 混合权重
    MILVUS_CONFIG,  # Milvus 配置
    PDF_DATA_DIR,
    RETRIEVAL_MODE,
)

# 创建向量模型
from contexts.medical_qa.infrastructure.embeddings import create_embeddings

# metric_type: "IP" → Inner Product（内积）  L2 欧式距离  COS 余弦相似度
# 如果你的医学 RAG 系统数据量已经很大（比如百万级以上文档块），
# FLAT 的查询延迟成为瓶颈，改成 HNSW 可以大幅提升检索速度，
# 代价是召回率不再是 100%（可能偶尔漏掉最相关的文档）
DENSE_INDEX = {"metric_type": "IP", "index_type": "FLAT"}
# 稀疏向量（sparse） :关键词精确匹配	药名 “阿司匹林”、编号、专有名词
# "BM25" 这是经典的文本相关性打分（关键词匹配 + 词频 + 文档长度归一化）
# 是关键字检索打分的一种算法
# "SPARSE_INVERTED_INDEX" → 稀疏倒排索引。
SPARSE_INDEX = {"metric_type": "BM25", "index_type": "SPARSE_INVERTED_INDEX"}
# 在 Milvus 建表时，schema 里会这样定义：
# FieldSchema(name="dense",  dtype=DataType.FLOAT_VECTOR,   dim=768)
# FieldSchema(name="sparse", dtype=DataType.SPARSE_FLOAT_VECTOR)
VECTOR_FIELDS = ["dense", "sparse"]

# Milvus Lite 是进程内嵌的本地库，无需 keepalive 心跳；pymilvus 默认每 10s ping 一次，
# 会被内嵌 gRPC 服务端以 "too_many_pings" 限流（GOAWAY）。设为 INT_MAX（2^31-1）即关闭心跳。
GRPC_OPTIONS = {"grpc.keepalive_time_ms": 2**31 - 1}


# 页眉/页脚裁剪比例（按页高百分比）。医学期刊页眉通常是刊名/卷期/页码，页脚是页码/DOI。
HEADER_RATIO = 0.09  # 顶部 9% 视为页眉
FOOTER_RATIO = 0.04  # 底部 4% 视为页脚
# 双栏检测参数：栏缝最小宽度（磅），以及栏缝中心允许出现的页面水平比例区间。
COLUMN_GAP_MIN = 15.0
COLUMN_BAND = (0.25, 0.75)  # 栏缝中心须落在页宽的 25%~75% 之间，排除边距与整页表格内部的大间隙

REFERENCES_MARKERS = ["参考文献", "References", "REFERENCES"]


def _find_column_boundary(page, top: float, bottom: float):
    """在正文区域内检测双栏栏缝的 x 坐标；单栏或未检出返回 None。

    原理：把正文每个词的横向中点排序，找「宽度足够大、且最靠近页面水平中线」的间隙。
    选「最靠近中线」而非「最宽」，是因为整页表格内部常出现比栏缝更宽的间隙，
    只有栏缝才稳定地贴着页面中线。
    """
    words = [w for w in page.extract_words() if top <= w["top"] <= bottom]
    if not words:
        return None
    xs = sorted((w["x0"] + w["x1"]) / 2 for w in words)
    width = page.width
    lo, hi = width * COLUMN_BAND[0], width * COLUMN_BAND[1]
    center = width / 2
    best = None
    best_dist = None
    for a, b in zip(xs, xs[1:]):
        gap = b - a
        if gap < COLUMN_GAP_MIN:
            continue
        mid = (a + b) / 2
        if not (lo <= mid <= hi):
            continue
        dist = abs(mid - center)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best = mid
    return best


def _extract_page_text(page) -> str:
    """提取单页正文：裁掉页眉/页脚，双栏按「左栏→右栏」顺序拼接。"""
    h, w = page.height, page.width
    top = h * HEADER_RATIO
    bottom = h * (1 - FOOTER_RATIO)
    # 页眉/页脚用 filter() 严格过滤：crop() 会把「跨裁剪线」的文字裁剪后保留，
    # 导致刊名/页码这类与正文首行贴得很近的页眉泄漏进来；filter() 只保留完全落在正文区内的对象。
    body = page.filter(lambda o: o["top"] >= top and o["bottom"] <= bottom)
    boundary = _find_column_boundary(page, top, bottom)
    if boundary is None:
        return (body.extract_text() or "").strip()
    left = body.filter(lambda o: (o["x0"] + o["x1"]) / 2 < boundary)
    right = body.filter(lambda o: (o["x0"] + o["x1"]) / 2 >= boundary)
    parts = [(left.extract_text() or "").strip(), (right.extract_text() or "").strip()]
    return "\n".join(x for x in parts if x)


def _is_reference_heading(line: str) -> bool:
    """判断一行是否为「参考文献 / References」标题（独立成行且短）。"""
    s = line.strip().strip("[]【】()（）：:。. \t")
    if not s or len(s) > 20:
        return False
    for m in REFERENCES_MARKERS:
        if s == m or s.startswith(m + "["):
            return True
    return False


def _strip_references(pages: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
    """从「参考文献 / References」标题起截断，去掉文末参考文献部分（含其后的所有页）。"""
    out: List[Tuple[int, str]] = []
    for page_no, text in pages:
        lines = text.split("\n")
        cut = None
        for i, line in enumerate(lines):
            if _is_reference_heading(line):
                cut = i
                break
        if cut is not None:
            head = "\n".join(lines[:cut]).strip()
            if head:
                out.append((page_no, head))
            break  # 参考文献及之后的所有页都不再收录
        out.append((page_no, text))
    return out


def _extract_pdf_pages_pymupdf(path: str) -> List[Tuple[int, str]]:
    """pymupdf 朴素提取（兜底）：个别 PDF 缺 /Root 对象或字体缺 ToUnicode CMap，
    pdfplumber/pdfminer、pypdf 都会解析失败或提不出文字，退回 pymupdf 兜底。

    pymupdf 对字形渲染走自己的字符映射回退，即使字体 toUnicode=None 也能稳定取出可读文字
    （这些 PDF 在阅读器里能正常显示，问题只出在「字形编码 → Unicode 字符」映射缺失）。
    代价是双栏文字会逐行交错、页眉/页脚仍在，但至少不丢文献；参考文献仍在 _strip_references 中去除。
    """
    try:
        doc = pymupdf.open(path)
        pages: List[Tuple[int, str]] = []
        for i, page in enumerate(doc):
            text = (page.get_text() or "").strip()
            if text:
                pages.append((i + 1, text))
        doc.close()
        return pages
    except Exception as e:  # noqa: BLE001 —— pymupdf 也失败时放弃该篇，由上层跳过
        print(f"[警告] pymupdf 也无法解析 {os.path.basename(path)}（{e}）")
        return []


def _extract_pdf_pages(path: str) -> List[Tuple[int, str]]:
    """提取单个 PDF 每页正文文本，返回 [(页码, 文本), ...]，跳过空白页。

    相对原来用 pypdf 的朴素提取，新增三项处理：
    1. 双栏排版按「左栏→右栏」顺序拼接，避免两栏文字被逐行交错；
    2. 裁掉页眉（刊名/卷期/页码）与页脚（页码/DOI）；
    3. 去掉文末参考文献部分。
    """
    pages: List[Tuple[int, str]] = []
    try:
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = _extract_page_text(page)
                if text:
                    pages.append((i + 1, text))
    except Exception as e:  # noqa: BLE001 —— pdfminer 对部分 PDF 结构报错，退回 pymupdf 兜底
        print(f"[警告] pdfplumber 无法解析 {os.path.basename(path)}，退回 pymupdf 朴素提取（{e}）")
        pages = _extract_pdf_pages_pymupdf(path)
    return _strip_references(pages)


def prepare_documents(pdf_dir: str = PDF_DATA_DIR) -> List[Document]:
    """
    输入：pdf 的路径  目的是读取里面的pdf
    输出：Document列表
    读取目录下的 PDF 医学文献，按页切片后转成 Document 列表。
    每个切片带 doc_id（可回溯原文）、source（源文件名）、page（页码）元数据。
    最关键的 page_content 字段是切分出来的文本片段，其他的是文档元数据。
    600控制“每个chunk最大容量”，100控制“两个chunk之间重复多少”，实际每个chunk大小≤600，新增信息量通常≈500。
    本项目设置chunk_size=600，表示每个切片的最大长度控制在600字符以内。chunk_overlap=100表示相邻切片之间保留100字符上下文，
    因此连续chunk之间实际新增内容大约为500字符。但由于采用RecursiveCharacterTextSplitter，
    并优先按照段落、句子等语义边界切分，因此实际chunk长度可能小于600，而不会为了满足长度而破坏语义。
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        length_function=len,
    )

    pdf_files = sorted(f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"目录 {pdf_dir} 下没有找到任何 PDF 文件")

    docs: List[Document] = []
    for filename in pdf_files:
        path = os.path.join(pdf_dir, filename)
        pages = _extract_pdf_pages(path)
        if not pages:
            print(
                f"[警告] {filename} 未提取到任何文字，可能是扫描版 PDF，跳过（需先 OCR）"
            )
            continue
        for page_no, text in pages:
            for chunk in splitter.split_text(text):
                docs.append(
                    Document(
                        page_content=chunk,  # 文本内容
                        metadata={  # 为切分出来的文档打标签
                            "doc_id": str(uuid.uuid4()),  # 随机生成 doc_id
                            "source": filename,  # 源文件名  为什么需要他？ 方便溯源
                            "page": page_no,  # 页码
                        },
                    )
                )
    return docs


class MilvusVectorStore:
    """Milvus 向量库封装：dense + sparse 双字段，默认 dense 单路、可选双路融合检索。"""

    def __init__(self, uri: str = None):
        self.uri = uri or MILVUS_CONFIG["uri"]
        self.embeddings = create_embeddings()
        self.vectorstore = None

    def create(self, docs: List[Document], drop_old: bool = False):
        """
        输入： Document文档列表  已经切片好的
        过程： 将文档选择10个 初始化  入库  ---> 剩余的分批次
        从文档新建向量库（首批建 schema，其余分批写入）。
        """
        init_docs = docs[:10]
        # 把文档转换成向量存储到 向量数据库 并且返回一个对象vectorstore
        self.vectorstore = Milvus.from_documents(
            documents=init_docs,  # 文档
            embedding=self.embeddings,  # 嵌入模型
            builtin_function=BM25BuiltInFunction(),  #  用BM25 指标算法计算文档的匹配度
            index_params=[DENSE_INDEX, SPARSE_INDEX],  #  创建两个索引
            vector_field=VECTOR_FIELDS,  # 会在这两个字段上分别创建 各自的索引
            connection_args={"uri": self.uri, "grpc_options": GRPC_OPTIONS},
            #   查询时，允许读到“有一定延迟但不超过界”的数据。 Milvus 保证你读到的数据不会旧太多（默认界是几秒级），但不保证是绝对最新。
            # 特点：
            # 比 Strong  可以拿到最新数据；
            # 比 Eventually 可靠（不会读到太旧的数据）  在分布式架构中 有一个叫做最终一致性的概念
            # 12306 买票的
            # 是 Milvus 默认推荐的级别，绝大多数场景够用。
            consistency_level="Bounded",  # 持久化方式
            drop_old=drop_old,
        )
        # 剩余文档分批写入，避免一次性写入过多
        batch_size = 200
        for i in range(10, len(docs), batch_size):
            self.vectorstore.add_documents(docs[i : i + batch_size])
            print(f"已写入 {min(i + batch_size, len(docs))}/{len(docs)} 条")
        # 索引构建用的是 dual-field（dense + sparse），构建完成后切回 dense 单路检索，
        # 避免同一次进程里首次查询就走 hybrid 加权融合而报错
        # 之前我们在要查询的是时候需要先load
        return self.load()  # 返回一个可以操作数据库的对象

    def load(self):
        """加载已存在的向量库。
        RETRIEVAL_MODE=dense（默认）：只加载 dense 单字段，单路检索。
          —— 刻意不传 builtin_function、vector_field 只传 "dense"，否则
             langchain-milvus 会判定为 multi-vector 走 hybrid 加权融合。
             score 由 dense 索引 metric_type=IP 读取，等价余弦相似度。
        RETRIEVAL_MODE=hybrid：加载 dense + sparse 双字段 + BM25，双路加权融合。
        """
        if RETRIEVAL_MODE == "hybrid":
            self.vectorstore = Milvus(
                embedding_function=self.embeddings,
                vector_field=["dense", "sparse"],
                builtin_function=BM25BuiltInFunction(),
                index_params=[DENSE_INDEX, SPARSE_INDEX],
                connection_args={"uri": self.uri, "grpc_options": GRPC_OPTIONS},
            )
        else:
            self.vectorstore = Milvus(
                embedding_function=self.embeddings,
                vector_field="dense",
                index_params=[DENSE_INDEX],
                connection_args={"uri": self.uri, "grpc_options": GRPC_OPTIONS},
            )
        return self.vectorstore

    def search(
        self, query: str, k: int = 10, score_threshold: float = 0.65
    ) -> List[Document]:
        """检索并按相似度阈值过滤无关结果。
        dense 模式：similarity_search_with_score 走 dense 单路，score 为 IP 内积
        （embedding 归一化后等价余弦相似度，范围 [-1, 1]）。
        hybrid 模式：dense + sparse 加权融合，score 为融合后的归一化分数。
        低于 score_threshold 的片段直接丢弃；分数写入 doc.metadata["score"] 供上层标注。
        score_threshold 为 None 时不过滤，保持 top-k 行为。
        """
        if RETRIEVAL_MODE == "hybrid":
            results = self.vectorstore.similarity_search_with_score(
                query,
                k=k,
                ranker_type="weighted",
                ranker_params={"weights": HYBRID_WEIGHTS},
            )
        else:
            results = self.vectorstore.similarity_search_with_score(query, k=k)

        docs: List[Document] = []
        for doc, score in results:
            if score_threshold is not None and score < score_threshold:
                continue
            doc.metadata = {**doc.metadata, "score": round(score, 4)}
            docs.append(doc)
        return docs


if __name__ == "__main__":
    print("从 PDF 医学文献构建 RAG 索引 ...")
    docs = prepare_documents()
    print(f"共 {len(docs)} 条文献切片")

    store = MilvusVectorStore()
    store.create(docs, drop_old=True)
    print("索引构建完成。")
