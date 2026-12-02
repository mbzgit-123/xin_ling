# -*- coding: utf-8 -*-
"""
Redis 缓存层独立测试（不依赖 Neo4j / 大模型）

用带计数器的 mock 计算函数验证缓存命中/未命中行为，只测缓存层本身。
运行前提：Redis 已在 127.0.0.1:6379 启动。
运行方式（在项目根目录）：python -m tests.test_redis_cache
"""
import time

from contexts.medical_qa.infrastructure.cache import redis_manager

calls = {"count": 0}


def fake_compute():
    """模拟一次昂贵的计算（图谱 + LLM）。"""
    calls["count"] += 1
    time.sleep(0.05)  # 模拟耗时
    return f"这是计算结果，已计算 {calls['count']} 次"


def main():
    q = "糖尿病有什么饮食建议？"

    # 第 1 次：未命中，应触发计算
    t0 = time.time()
    ans1 = redis_manager.get_or_compute(q, fake_compute)
    t1 = time.time()
    print(f"[1] 回答: {ans1}")
    print(f"[1] 耗时: {(t1 - t0) * 1000:.1f}ms, 累计计算次数: {calls['count']}")

    # 第 2 次：应命中缓存，不再计算
    t2 = time.time()
    ans2 = redis_manager.get_or_compute(q, fake_compute)
    t3 = time.time()
    print(f"[2] 回答: {ans2}")
    print(f"[2] 耗时: {(t3 - t2) * 1000:.1f}ms, 累计计算次数: {calls['count']}")

    assert calls["count"] == 1, "第二次应命中缓存，不应重复计算"
    assert ans1 == ans2, "缓存命中结果应与首次一致"

    # 第 3 次：验证负缓存（空结果）
    empty_q = "这是一个会得到空结果的问题"
    ans3 = redis_manager.get_or_compute(empty_q, lambda: None)
    print(f"[3] 空结果问题 -> 回答: {ans3!r}")

    print("\n✅ 缓存命中/未命中行为验证通过")


if __name__ == "__main__":
    main()
