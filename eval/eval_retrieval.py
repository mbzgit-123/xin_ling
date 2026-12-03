# -*- coding: utf-8 -*-
"""纯向量库检索召回率评测：直接调用 MilvusVectorStore.search()，
按 metadata["source"] 判断 top-k 是否命中预期文献，计算 Recall@k 与 MRR。

与 eval_agent.py 的区别：
  - eval_agent.py 测「端到端答案」是否命中关键事实（受生成模型 / 护栏影响）；
  - 本脚本测「检索层」能否把正确文献捞进 top-k（只经过向量检索，不经生成）。

用法（在项目根目录「杏林/」下运行，因为 config.py 用相对 CWD 路径）：
    python -m eval.eval_retrieval                 # 默认统计 Recall@1/3/5/10 + MRR
    python -m eval.eval_retrieval --k 5 10        # 只统计指定 k
    python -m eval.eval_retrieval --threshold 0.65  # 用生产阈值过滤后再统计
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from contexts.medical_qa.config import MILVUS_CONFIG, RETRIEVAL_MODE
from contexts.medical_qa.infrastructure.vectorstore import MilvusVectorStore

# 检索评测集：question + source_kw（预期来源 PDF 文件名中必须包含的关键词）。
# 只收录「答案明确来自某篇 PDF 文献」的题；图谱题不参与检索评测。
# corrupted=True 表示该来源 PDF 字体损坏、未被索引，预期 miss，不计入汇总指标。
RETRIEVAL_CASES = [
    {
        "id": "rag001",
        "question": "非侵入性迷走神经刺激如何改善脑卒中后上肢运动障碍？",
        "source_kw": "迷走神经刺激",
        "note": "《非侵入性迷走神经刺激治疗脑卒中后上肢运动障碍的研究进展》",
    },
    {
        "id": "rag002",
        "question": "鞣花酸如何改善博来霉素诱导的肺损伤？",
        "source_kw": "鞣花酸",
        "note": "《鞣花酸改善博来霉素诱导肺损伤的机制》",
    },
    {
        "id": "rag003",
        "question": "间充质干细胞外泌体通过什么机制治疗强迫症？",
        "source_kw": "间充质干细胞外泌体",
        "note": "《RVG修饰的间充质干细胞外泌体通过转变小胶质细胞极性治疗强迫症》",
    },
    {
        "id": "both001",
        "question": "高血压患者的睡眠质量受哪些因素影响？",
        "source_kw": "睡眠质量",
        "note": "《中国H型高血压患者自述睡眠质量及其影响因素分析》",
    },
    {
        "id": "both002",
        "question": "糖尿病住院病人的能量需要如何估算？",
        "source_kw": "能量需要",
        "note": "《糖尿病住院病人的能量需要》",
    },
]


def _find_hit(docs, source_kw: str):
    """在检索结果中找首个「来源文件名包含 source_kw」的文档，返回 0-based rank；未命中返回 None。"""
    for rank, doc in enumerate(docs):
        if source_kw in (doc.metadata.get("source") or ""):
            return rank
    return None


def main():
    parser = argparse.ArgumentParser(description="纯向量库检索召回率评测")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 10], help="要统计的 top-k 值")
    parser.add_argument("--top", type=int, default=10, help="实际检索返回的候选数（需 ≥ max(k)）")
    parser.add_argument("--threshold", type=float, default=None, help="相似度阈值，None=不过滤")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    max_top = max(max(args.k), args.top)

    print("加载向量库 ......")
    if not Path(MILVUS_CONFIG["uri"]).exists():
        raise FileNotFoundError(
            f"未找到向量库 {MILVUS_CONFIG['uri']}，请先运行 "
            f"`python -m contexts.medical_qa.infrastructure.vectorstore` 构建索引"
        )
    store = MilvusVectorStore()
    store.load()
    print(f"检索模式：{RETRIEVAL_MODE}；返回候选数：{max_top}；阈值：{args.threshold}")

    results = []
    for case in RETRIEVAL_CASES:
        q = case["question"]
        kw = case["source_kw"]
        docs = store.search(q, k=max_top, score_threshold=args.threshold)
        rank = _find_hit(docs, kw)
        rec = {
            "id": case["id"],
            "question": q,
            "source_kw": kw,
            "note": case.get("note", ""),
            "corrupted": case.get("corrupted", False),
            "hit": rank is not None,
            "rank": rank,  # 0-based，未命中为 None
            "mrr": round(1.0 / (rank + 1), 4) if rank is not None else 0.0,
            "retrieved_sources": [d.metadata.get("source", "") for d in docs],
            "top_scores": [d.metadata.get("score") for d in docs],
        }
        results.append(rec)
        flag = "命中" if rec["hit"] else "未命中"
        rk = f"rank={rank + 1}" if rec["hit"] else "-"
        print(f"  [{case['id']}] {flag} {rk}  {q}")

    print(f"\n{'=' * 60}")
    print("逐题明细：")
    for rec in results:
        print(f"\n  [{rec['id']}] {rec['question']}")
        print(f"    预期来源：{rec['note']}")
        if rec["corrupted"]:
            print("    [注意] 该来源 PDF 字体损坏、未被索引（预期 miss，不计入汇总）")
        if rec["hit"]:
            print(f"    命中：rank={rec['rank'] + 1}  来源={rec['retrieved_sources'][rec['rank']]}")
        else:
            print(f"    未命中 top-{max_top}")
        print(f"    实际 top-{max_top} 来源：{rec['retrieved_sources']}")
        print(f"    对应分数：{rec['top_scores']}")

    # 汇总指标：只统计非损坏来源的用例，避免被索引缺口拉低
    clean = [r for r in results if not r["corrupted"]]
    n = len(clean)
    print(f"\n{'=' * 60}")
    print(f"汇总指标（基于 {n} 个有效用例；另有 {len(results) - n} 个损坏来源用例已单独标出）：")
    for k in args.k:
        recall = sum(1 for r in clean if r["rank"] is not None and r["rank"] < k) / n
        print(f"  Recall@{k}: {recall:.3f}")
    mrr = sum(r["mrr"] for r in clean) / n if n else 0.0
    print(f"  MRR: {mrr:.3f}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out_dir) / f"eval_result_retrieval_{ts}.json"
    summary = {
        "k": args.k,
        "top": max_top,
        "threshold": args.threshold,
        "mode": RETRIEVAL_MODE,
        "n_valid": n,
        "n_corrupted": len(results) - n,
        "mrr": mrr,
        "recall_at_k": {
            f"@{k}": round(
                sum(1 for r in clean if r["rank"] is not None and r["rank"] < k) / n, 3
            )
            for k in args.k
        },
    }
    out_path.write_text(
        json.dumps({"summary": summary, "detail": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n结果已保存：{out_path}")


if __name__ == "__main__":
    main()
