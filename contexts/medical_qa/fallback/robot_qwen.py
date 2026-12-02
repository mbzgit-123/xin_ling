import os
import time

from contexts.medical_qa.fallback.question_classifier_v2 import QuestionClassifier
from contexts.medical_qa.fallback.question_parser_v2 import QuestionParser
from contexts.medical_qa.fallback.answer_search_v2 import AnswerSearcher

import requests
from typing import Dict, Any, Optional
from contexts.medical_qa import config


class xing_lin:
    """
    杏林医疗智能问答机器人主类（增强版）
    整合问题分类、问题解析、答案搜索和大
    语言模型生成四个核心模块
    实现基于知识图谱的精准问答和基于 LLM 的生成式问答的混合系统
    """

    def __init__(self):
        """
        初始化机器人的四个核心组件
        """
        # 1. 问题分类器：识别用户问题中的医疗实体和问题类型
        print("初始化 QuestionClassifier...... ")
        self.classifier = QuestionClassifier()
        # 2. 问题解析器：根据问题类型生成 Neo4j 查询语句
        print("初始化 QuestionParser...... ")
        self.parser = QuestionParser()
        # 3. 答案搜索器：执行查询并生成自然语言回复
        print("初始化 AnswerSearcher...... ")
        self.searcher = AnswerSearcher()
        # API 配置
        api_config = config.AI_API_CONFIG
        self.api_key = api_config.get("api_key")
        # self.api_key = os.getenv("AI_API_KEY")

        self.base_url = api_config.get("base_url")
        self.model = api_config.get("model", "qwen-plus")
        # 系统提示词，用于引导 Qwen 模型以医疗助手身份回答，要给他限定一个角色
        # 在实际的开发中这个非常重要
        self.system_prompt = (
            "你是一位专业、友善的医疗健康助手。请根据你的医学知识，"
            "为用户提供准确、有帮助的健康建议。请注意：\n"
            "1. 对于具体疾病诊断，请建议用户就医咨询专业医生\n"
            "2. 可以提供健康生活方式、预防保健等建议\n"
            "3. 用简洁易懂的语言解释医学知识\n"
            "4. 如果涉及处方药，请提醒用户遵医嘱使用"
        )
        print("您好 , 我是杏林 AI 助理 , 希望可以帮到您 , 祝您身体安康 , 快乐常伴~")

    def _call_api(self, prompt: str) -> Optional[Dict[str, Any]]:
        """
        调用大模型API
        Args:
            prompt: 提示词 包括了预准备的system_prompt+用户问题
        Returns:
            API响应字典，包含 raw_response 字段
        """
        # 配置请求头信息
        headers = {
            "Authorization": f"Bearer {self.api_key}",  # 认证信息 （API密钥）
            "Content-Type": "application/json",  # 请求的数据格式是 json （你发送的数据格式)
        }
        # 构建请求体，有些地方叫做载荷信息，本质就是你要弄传递给模型的内容
        payload = {
            "model": self.model,  # 模型名称
            "messages": [{"role": "user", "content": prompt}],  # 提示词
            # 温度参数，控制生成的回复的多样性，如何太大生成的内容更具有发散性，可能出现幻觉（胡说八道）
            # 太小的话 回答的问题精准但是可能会很死板，一般在0.4-070之间
            "temperature": 0.7,
            "max_tokens": 2000,  # 生成内容的最大token数
        }

        try:
            # 发型post请求
            response = requests.post(
                self.base_url, headers=headers, json=payload, timeout=60
            )

            if response.status_code == 200:
                # 把响应的数据转换为json格式（原始格式可能就是普通的文本）
                result = response.json()
                # content就是模型回答的内容
                content = result.get("choices")[0].get("message").get("content", "")
                # 返回的格式也是json
                return {"raw_response": content.strip() if content else ""}
            else:
                print(f"API请求失败: {response.status_code} - {response.text}")
                return None

        except requests.exceptions.Timeout:
            print("API请求超时")
            return None
        except requests.exceptions.RequestException as e:
            print(f"API请求异常: {e}")
            return None

    def _generate_by_llm(self, question: str) -> str:
        """
        调用 Qwen 大模型生成回复
        Args:
            question: 用户问题
        Returns:
            模型生成的回复
        """
        # 构造完整的提示词，包含系统提示和用户问题 (系统提示词+用户提示词)
        full_prompt = f"{self.system_prompt}\n\n用户问题：{question}\n\n请回答："

        result = self._call_api(full_prompt)

        if result:
            # 从返回结果中提取回复内容
            content = result.get("raw_response", "")
            if content:
                return content
            return "抱歉，我现在无法回答这个问题，请稍后再试。"
        else:
            return "抱歉，网络请求失败，请检查网络连接后重试。"

    def chat_main(self, sentence):
        """
        聊天主函数：处理用户输入的问题，返回智能回复
        采用混合问答策略：
        1. 优先使用知识图谱进行精准问答
        2. 当知识图谱无法回答时，回退到大语言模型生成回复
        参数: sentence: 用户输入的问题字符串
        返回:  answer: 机器人的回复内容
        """
        # ========== 第一步：问题分类 ==========
        res_classify = self.classifier.classify(sentence)

        # 如果无法分类到症状、食品、药品等相关问题上，则进入 LLM 生成
        if not res_classify:
            return self._generate_by_llm(sentence)

        # ========== 第二步：问题解析 ==========
        # 对分类后的问题进行解析，组装成 Neo4j 查询语句
        res_sql = self.parser.parser_main(res_classify)

        # 同理，如果无法生成有效查询语句，进入到生成模型的回复逻辑
        if not res_sql:
            return self._generate_by_llm(sentence)

        # ========== 第三步：答案搜索 ==========
        # 利用查询语句，直接调用答案搜索器查询 Neo4j，得到最终答案
        final_answers = self.searcher.search_main(res_sql)

        # ========== 第四步：返回结果 ==========
        # 无法查询到相关答案时，则返回生成式模型的回复，否则将若干答案分行返回
        if not final_answers:
            return self._generate_by_llm(sentence)
        else:
            return "\n".join(final_answers)


if __name__ == "__main__":
    # ========== 程序入口点 ==========
    # 实例化杏林机器人
    print("初始化 AI 杏林 ...... ")
    start_time = time.time()
    xing_lin_bot = xing_lin()
    end_time = time.time()
    print("初始化耗时{}s".format(end_time - start_time))

    # ========== 无限循环多轮对话 ==========
    while True:
        question = input("用户:")
        # 检查是否退出
        if question == "Q" or question == "q":
            print("感谢您的使用，再见！")
            break

        # 获取回复并输出
        answer = xing_lin_bot.chat_main(question)
        print("AI 杏林:", answer)
        print("\n")
