# -*- coding: utf-8 -*-
"""
Redis 缓存层（生产级）

从《医疗健康 AI Agent 项目开发》讲义第 10 章移植，解决 V1.0 的四大生产问题：

1. 大 Key            -> 每个问题用 MD5 生成独立 key（可独立 TTL、可迁移）
2. 连接池每次新建      -> 类变量单例连接池，全局共享
3. 无并发保护         -> 分布式互斥锁（防缓存击穿）
4. 固定 TTL 引发雪崩   -> TTL 随机抖动 ±10%（防缓存雪崩）

对外核心接口：redis_manager.get_or_compute(question, compute_func)
"""
import hashlib
import random
import time
import uuid
from typing import Callable, Optional

import redis


class RedisClientWrapper:
    # 类变量：所有实例共享同一个连接池，避免每次调用都新建连接
    _pool = None

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 6379,
        db: int = 0,
        password: Optional[str] = None,
        max_connections: int = 100,
    ):
        if RedisClientWrapper._pool is None:
            RedisClientWrapper._pool = redis.ConnectionPool(
                host=host,
                port=port,
                db=db,
                password=password,
                max_connections=max_connections,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=5,
            )
        self.client = redis.StrictRedis(connection_pool=RedisClientWrapper._pool)
        # 原子释放锁：只有「持有锁的线程/进程」才能删锁，防止误删他人的锁
        self.unlock_script = self.client.register_script(
            """
            if redis.call("get", KEYS[1]) == ARGV[1] then
                return redis.call("del", KEYS[1])
            else
                return 0
            end
            """
        )

    @staticmethod
    def _generate_key(text: str, prefix: str = "llm:cache:") -> str:
        """用 MD5 把原始问题映射成稳定、短小的 key，避免大 Key 问题。"""
        hash_obj = hashlib.md5(text.encode("utf-8"))
        return f"{prefix}{hash_obj.hexdigest()}"

    # ---- 分布式锁（防缓存击穿） ----
    def acquire_lock(
        self, lock_name: str, acquire_timeout: int = 3, lock_timeout: int = 10
    ) -> Optional[str]:
        """SET NX EX 抢锁。返回锁 token（UUID），抢不到返回 None。"""
        identifier = str(uuid.uuid4())
        lock_key = f"lock:{lock_name}"
        end = time.time() + acquire_timeout
        while time.time() < end:
            if self.client.set(lock_key, identifier, ex=lock_timeout, nx=True):
                return identifier
            time.sleep(0.01)
        return None

    def release_lock(self, lock_name: str, identifier: str) -> bool:
        """用 Lua 脚本原子地比较并删除锁，只有 token 匹配才释放。"""
        lock_key = f"lock:{lock_name}"
        result = self.unlock_script(keys=[lock_key], args=[identifier])
        return bool(result)

    # ---- 缓存读写 ----
    def set_answer(self, question: str, answer: str, expire_time: int = 3600) -> None:
        """写缓存，TTL 加 ±10% 随机抖动，避免大量 key 同时过期引发雪崩。"""
        key = self._generate_key(question)
        jitter = random.randint(int(-expire_time * 0.1), int(expire_time * 0.1))
        real_expire = expire_time + jitter
        self.client.setex(key, real_expire, answer)

    def get_answer(self, question: str) -> Optional[str]:
        key = self._generate_key(question)
        val = self.client.get(key)
        if val:
            if val == "<EMPTY>":  # 穿透占位符（负缓存）
                return None
            return val
        return None

    def _compute_uncached(self, question: str, compute_func: Callable[[], str]) -> str:
        """抢锁成功后的完整计算路径（双重检查 + 回写）。"""
        hash_key = hashlib.md5(question.encode("utf-8")).hexdigest()
        lock_token = self.acquire_lock(hash_key)
        if lock_token:
            try:
                # 双重检查：抢到锁后再次读缓存，避免重复调用 LLM
                cached_ans_retry = self.get_answer(question)
                if cached_ans_retry:
                    print("REDIS HIT (Double Check) !!!")
                    return cached_ans_retry

                # 真正执行计算（图谱 + 大模型）
                answer = compute_func()

                if answer:
                    self.set_answer(question, answer)
                else:
                    # 空结果也缓存 60s（负缓存），拦截无效问题，防穿透
                    self.client.setex(self._generate_key(question), 60, "<EMPTY>")
                return answer
            finally:
                self.release_lock(hash_key, lock_token)
        else:
            # 没抢到锁 -> 说明别的线程正在算，等待后重试读缓存
            time.sleep(0.1)
            return self.get_answer(question) or "System busy, calculating..."

    def get_or_compute(self, question: str, compute_func: Callable[[], str]) -> str:
        """缓存优先：命中直接返回，未命中则抢锁计算并回写。"""
        # 1. 先读缓存
        try:
            cached_ans = self.get_answer(question)
        except redis.RedisError:
            # Redis 不可用时降级为直接计算：缓存只做优化，不做硬依赖
            return compute_func()

        if cached_ans:
            print("REDIS HIT !!!")
            return cached_ans

        # 2. 未命中 -> 走「抢锁 + 双重检查 + 回写」路径
        try:
            return self._compute_uncached(question, compute_func)
        except redis.RedisError:
            # 计算过程中 Redis 掉线：保底直接计算，避免因缓存故障而答不了题
            return compute_func()


# 全局单例，业务侧直接 import 使用
redis_manager = RedisClientWrapper()
