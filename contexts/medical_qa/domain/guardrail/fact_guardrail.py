# -*- coding: utf-8 -*-
"""
事实护栏（防幻觉后处理）：答案输出前，用 LLM 核查答案中的关键医学陈述
是否都能在参考上下文中找到依据。核查失败时降级放行，不阻塞主流程。
"""

import json
from typing import Any, Dict
from contexts.medical_qa.domain.ports import LLM

FACT_CHECK_SYSTEM = (
    "你是一个医学事实核查员。你的任务是判断「待核查答案」中的核心医学事实"
    "是否与「参考上下文」一致、有没有凭空捏造的关键医学事实，从而防止模型编造不真实的信息。"
    "注意：答案中合理的补充说明、一般性健康建议（如「多休息、多喝水」）、语气词、连接词"
    "不要求与上下文逐字对应，不应据此判定为无依据。"
)

FACT_CHECK_USER = """请核查下面答案的事实性。

<参考上下文>
 {context}
</参考上下文>

<待核查答案>
 {answer}
</待核查答案>

要求：
1. 只提取答案中的核心医学事实（疾病名称、症状、病因、治疗方式、药品、就诊科室、检查项目、预防措施等），忽略一般性建议、语气词、连接词。
2. 逐条判断这些核心医学事实是否与参考上下文一致。
3. 只有当核心医学事实与上下文明显矛盾、或凭空捏造了上下文不存在的关键医学事实时，才判定 grounded=false；合理的一般性建议或补充说明不判 false。
4. 只输出一个 JSON 对象，不要输出任何多余文字，格式如下：
{{"grounded": true 或 false, "unsupported": ["无依据的陈述1", "无依据的陈述2"], "reason": "一句话说明"}}
"""


def _strip_fence(text: str) -> str:
    """清理 LLM 可能输出的 markdown 代码块包裹。"""
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
        t = t.strip()
    return t


class FactGuardrail:
    """事实护栏：基于上下文核查答案，返回 {grounded, unsupported, reason}。"""

    def __init__(self, llm: LLM):
        self.llm = llm

    def check(self, answer: str, context: str) -> Dict[str, Any]:
        # context:是双路融合后的内容
        """核查答案是否有据可依。无上下文或解析失败时降级为放行（grounded=True）。"""
        if not context:
            return {
                "grounded": True,
                "unsupported": [],
                "reason": "无参考上下文，跳过核查",
            }

        raw = ""
        try:
            # 把答案和知识库内容塞进“事实检查 Prompt”。
            # 假设：answer = "阿司匹林可以治疗感冒。" context = "阿司匹林具有解热、镇痛作用。"
            # 假设 FACT_CHECK_USER 是：请判断下面的答案是否能够被参考资料支持。
            # 参考资料： {context}
            # 答案： {answer}
            # 那么 .format() 之后：
            """
            user_prompt
            就变成：
            请判断下面的答案是否能够被参考资料支持。
            参考资料：
            阿司匹林具有解热、镇痛作用。
            答案：
            阿司匹林可以治疗感冒。
            """
            # 也就是说：.format()  就是把变量填进模板里。
            user_prompt = FACT_CHECK_USER.format(context=context, answer=answer)
            # 假设 LLM 返回：
            """
             {
                "grounded": false,                  #这个答案没有完全得到知识库内容的支持。
                "unsupported": [
                    "阿司匹林可以治疗感冒"            #具体哪一句没有找到依据？
                ],
                "reason": "参考资料只说明阿司匹林具有解热、镇痛作用，没有说明可以治疗感冒。"   #为什么判定 grounded=false？
            }
            """
            # unsupported 不是 Python 自动判断出来的，而是负责事实核查的那个 LLM 判断后返回的。
            raw = self.llm.complete(FACT_CHECK_SYSTEM, user_prompt, temperature=0.0)
            parsed = json.loads(_strip_fence(raw))
            grounded = bool(parsed.get("grounded", True))
            unsupported = parsed.get("unsupported", []) or []
            reason = parsed.get("reason", "")
            return {
                "grounded": grounded,  # 基于事实的
                "unsupported": unsupported,
                "reason": reason,
                "raw": raw,
            }
        except Exception as e:  # noqa: BLE001 —— 护栏只降级、不阻塞
            return {
                "grounded": True,
                "unsupported": [],
                "reason": f"核查解析失败，跳过（{e}）",
                "raw": raw,
            }
