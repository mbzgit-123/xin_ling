# -*- coding: utf-8 -*-
"""
Web 入口独立测试（不依赖 Neo4j / Milvus / DeepSeek）

用 mock agent 替换真实 _build_agent，验证 /v1/chat 与 /health 端点行为。
运行方式（在项目根目录）：python -m tests.test_web
"""
from fastapi.testclient import TestClient

import contexts.medical_qa.interfaces.web as web


class FakeAgent:
    """替身 Agent：只回显 mode 与问题，隔离所有外部依赖。"""

    def __init__(self, mode):
        self.mode = mode

    def chat_main(self, question):
        return f"[{self.mode}] 模拟回答：{question}"


def main():
    # 替换掉重量级 agent 构建，隔离 Neo4j / Milvus / DeepSeek
    web._mode = "hybrid"
    web._use_cache = False
    web._build_agent = lambda mode: FakeAgent(mode)

    with TestClient(web.app) as client:
        # 1. 健康检查
        r = client.get("/health")
        assert r.status_code == 200, f"health 应返回 200，实际 {r.status_code}"
        assert r.json() == {"status": "ok", "mode": "hybrid"}

        # 2. 正常问答
        r = client.post("/v1/chat", json={"question": "感冒有什么症状?"})
        assert r.status_code == 200, f"chat 应返回 200，实际 {r.status_code}"
        body = r.json()
        assert body["answer"] == "[hybrid] 模拟回答：感冒有什么症状?"
        assert body["mode"] == "hybrid"
        assert body["error"] is None

        # 3. 缺少 question 字段 -> 422 参数校验失败
        r = client.post("/v1/chat", json={})
        assert r.status_code == 422, f"缺 question 应返回 422，实际 {r.status_code}"

    print("\n[OK] Web 端点行为验证通过")


if __name__ == "__main__":
    main()
