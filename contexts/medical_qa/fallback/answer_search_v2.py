import os
import json
import warnings
from neo4j import GraphDatabase
from contexts.medical_qa.config import NEO4J_CONFIG

# 忽略 Neo4j 的未知关系类型警告
warnings.filterwarnings("ignore", message=".*UnknownRelationshipTypeWarning.*")


class AnswerSearcher:
    """
    答案搜索器
    功能：执行 Cypher 查询语句，并根据问题类型生成自然语言回复
    """

    def __init__(self):
        # 设置返回结果的最大数量限制
        self.num_limit = 10
        # 初始化 Neo4j 数据库驱动
        self.driver = GraphDatabase.driver(**NEO4J_CONFIG)

    def search_main(self, sqls):
        """
        执行 Cypher 查询并获取结果

        参数:
            sqls: 查询语句列表，每个元素包含问题类型和 SQL 语句
                [{'question_type': 'disease_symptom', 'sql': [...]}]

        返回:
            final_answers: 格式化后的答案列表
        """
        final_answers = []

        # 开启 Neo4j 数据库会话
        with self.driver.session() as session:
            # 遍历每个查询任务
            for sql_ in sqls:
                question_type = sql_["question_type"]
                queries = sql_["sql"]
                answers = []

                # 执行所有相关的 Cypher 查询，收集结果
                for query in queries:
                    ress = session.run(query).data()
                    answers += ress

                # 根据问题类型和查询结果，生成格式化的自然语言回复
                final_answer = self.answer_prettify(question_type, answers)
                if final_answer:
                    final_answers.append(final_answer)

        return final_answers

    def answer_prettify(self, question_type, answers):
        """
        根据问题类型和查询结果，生成格式化的自然语言回复

        参数:
            question_type: 问题类型（如'disease_symptom', 'disease_cause'等）
            answers: 查询结果列表（从 Neo4j 返回的原始数据）

        返回:
            final_answer: 格式化后的自然语言回复字符串
        """
        final_answer = []

        # 如果没有查询结果，返回空字符串
        if not answers:
            return ""

        # ========== 症状相关查询 ==========
        # 查询疾病的症状
        if question_type == "disease_symptom":
            desc = [i["n.name"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}的症状包括:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}的相关症状 ".format(subject)
                )

        # 查询症状对应的疾病
        elif question_type == "symptom_disease":
            desc = [i["m.name"] for i in answers]
            subject = answers[0]["n.name"]
            try:
                final_answer = "症状{0}可能染上的疾病有:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于症状{0}可能染上的疾病 ".format(
                        subject
                    )
                )

        # ========== 病因查询 ==========
        elif question_type == "disease_cause":
            desc = [i["m.cause"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}可能的成因有:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}的可能成因 ".format(subject)
                )

        # ========== 预防措施查询 ==========
        elif question_type == "disease_prevent":
            desc = [i["m.prevent"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}的预防措施包括:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}的预防措施 ".format(subject)
                )

        # ========== 治疗周期查询 ==========
        elif question_type == "disease_lasttime":
            desc = [i["m.cure_lasttime"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}治疗可能持续的周期为:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}治疗的持续周期 ".format(
                        subject
                    )
                )

        # ========== 治疗方式查询 ==========
        elif question_type == "disease_cureway":
            desc = [";".join(i["m.cure_way"]) for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}可以尝试如下治疗:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}的治疗方法 ".format(subject)
                )

        # ========== 治愈概率查询 ==========
        elif question_type == "disease_cureprob":
            desc = [i["m.cured_prob"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}治愈的概率为 (仅供参考):{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}的治愈概率 ".format(subject)
                )

        # ========== 易感人群查询 ==========
        elif question_type == "disease_easyget":
            desc = [i["m.easy_get"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}的易感人群包括:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}的易感人群 ".format(subject)
                )

        # ========== 疾病描述查询 ==========
        elif question_type == "disease_desc":
            desc = [i["m.desc"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}, 了解一下:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}的疾病基本描述 ".format(
                        subject
                    )
                )

        # ========== 并发症查询 ==========
        elif question_type == "disease_acompany":
            # 从双向查询结果中提取并发症名称
            desc1 = [i["n.name"] for i in answers]
            desc2 = [i["m.name"] for i in answers]
            subject = answers[0]["m.name"]
            # 排除疾病本身
            desc = [i for i in desc1 + desc2 if i != subject]
            try:
                final_answer = "{0}的并发症包括:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}的相关并发症 ".format(
                        subject
                    )
                )

        # ========== 忌吃食品查询 ==========
        elif question_type == "disease_not_food":
            desc = [i["n.name"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}忌食的食物包括有:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}的忌吃食物 ".format(subject)
                )

        # ========== 宜吃食品查询 ==========
        elif question_type == "disease_do_food":
            # 只提取关系为"宜吃"的食品
            do_desc = [i["n.name"] for i in answers if i["r.name"] == "宜吃"]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}宜食的食物包括有:{1}".format(
                    subject, ";".join(list(set(do_desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到关于{0}的宜吃食物 ".format(subject)
                )

        # ========== 已知忌吃食品查疾病 ==========
        elif question_type == "food_not_disease":
            desc = [i["m.name"] for i in answers]
            subject = answers[0]["n.name"]
            try:
                final_answer = "患有{0}的人最好不要吃:{1}".format(
                    ";".join(list(set(desc))[: self.num_limit]), subject
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到忌吃{0}的相关疾病 ".format(subject)
                )

        # ========== 已知宜吃食品查疾病 ==========
        elif question_type == "food_do_disease":
            desc = [i["m.name"] for i in answers]
            subject = answers[0]["n.name"]
            try:
                final_answer = "患有{0}的人建议多试试:{1}".format(
                    ";".join(list(set(desc))[: self.num_limit]), subject
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到宜吃{0}的相关疾病 ".format(subject)
                )

        # ========== 推荐食谱查询 ==========
        elif question_type == "disease_food":
            desc = [i["n.name"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}推荐食谱包括:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = "对不起 , 杏林 AI 小助理没有找到{0}的推荐食谱 ".format(
                    subject
                )

        # ========== 推荐药品查询 ==========
        elif question_type == "disease_drug":
            desc = [i["n.name"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}推荐的药品包括:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = "对不起 , 杏林 AI 小助理没有找到{0}的推荐药品 ".format(
                    subject
                )

        # ========== 药品主治疾病查询 ==========
        elif question_type == "drug_disease":
            desc = [i["m.name"] for i in answers]
            subject = answers[0]["n.name"]
            try:
                final_answer = "{0}主治的疾病有:{1}, 可以试试 ".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到药品{0}的主治疾病 ".format(subject)
                )

        # ========== 检查项目查询 ==========
        elif question_type == "disease_check":
            desc = [i["n.name"] for i in answers]
            subject = answers[0]["m.name"]
            try:
                final_answer = "{0}通常可以通过以下方式检查出来:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到{0}的有效检出的方法 ".format(
                        subject
                    )
                )

        # ========== 已知检查项目查疾病 ==========
        elif question_type == "check_disease":
            desc = [i["m.name"] for i in answers]
            subject = answers[0]["n.name"]
            try:
                final_answer = "通常可以通过{0}检查出来的疾病有:{1}".format(
                    subject, ";".join(list(set(desc))[: self.num_limit])
                )
            except:
                final_answer = (
                    "对不起 , 杏林 AI 小助理没有找到{0}可以有效检出的疾病 ".format(
                        subject
                    )
                )

        return final_answer


if __name__ == "__main__":
    # 初始化答案搜索器
    ans = AnswerSearcher()
    print(ans)
