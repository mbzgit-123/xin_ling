# -*- coding: utf-8 -*-
"""领域层端口（Ports）。定义领域层所需的抽象接口（Protocol），由基础设施层的适配器实现，
从而把依赖方向从「领域 -> 基础设施」倒置为「基础设施 -> 领域」。"""

from typing import Any, Dict, List, Protocol

# 另外一种抽象的实现是  ABC + @abstractmethod  --->
""""
    class LLM(ABC):
        @abstractmethod
        def complete(
            self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 2048
        ) -> str: ...
"""


# 是隐式抽象 不强制子类显式继承或实现，Python 不会在实例化时报错。
class LLM(Protocol):
    """LLM 端口：领域层需要的文本补全能力。"""

    # 代码是没有实现的，是抽现方法
    def complete(
        self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 2048
    ) -> str: ...


class GraphStore(Protocol):
    """图存储端口：领域层需要的 Cypher 查询与只读校验能力。"""

    def query(self, cypher: str) -> List[Dict[str, Any]]: ...

    # 解释 生成的 cypher语句，本质是校验
    def explain(self, cypher: str) -> None: ...

    def close(self) -> None: ...
