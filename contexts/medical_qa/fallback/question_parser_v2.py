class QuestionParser:
    """
    问句解析器
    功能：根据问题分类结果，生成对应的 Neo4j Cypher 查询语句
    """

    def build_entitydict(self, args):
        """
        构建实体类型字典，将识别出的医疗实体按类型分组

        参数:
            args: 问题分类器返回的实体的字典 {实体名：[类型 1, 类型 2...]}

        返回:
            entity_dict: 按类型分组的实体字典 {类型：[实体 1, 实体 2...]}
            例如：{'disease': ['感冒', '发烧'], 'symptom': ['头痛', '咳嗽']}
        """
        entity_dict = {}
        for arg, types in args.items():
            for type in types:
                if type not in entity_dict:
                    entity_dict[type] = [arg]
                else:
                    entity_dict[type].append(arg)

        return entity_dict

    def parser_main(self, res_classify):
        """
        解析主函数：根据问题分类结果，生成对应的 Cypher 查询语句列表

        参数:
            res_classify: 问题分类器返回的结果字典
                - args: 识别出的医疗实体
                - question_types: 问题类型列表

        返回:
            sqls: Cypher 查询语句列表，每个元素包含问题类型和对应的 SQL
                [{'question_type': 'disease_symptom', 'sql': [...]}]
        """
        # 提取识别出的医疗实体
        args = res_classify["args"]

        # 将实体按类型分组
        entity_dict = self.build_entitydict(args)

        # 提取问题类型列表
        question_types = res_classify["question_types"]

        sqls = []

        # 遍历每个问题类型，生成对应的查询语句
        for question_type in question_types:
            sql_ = {}
            sql_["question_type"] = question_type
            sql = []

            # 根据不同的问题类型，调用相应的 SQL 生成方法
            if question_type == "disease_symptom":
                # 查询疾病的症状
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "symptom_disease":
                # 查询症状对应的疾病
                sql = self.sql_transfer(question_type, entity_dict.get("symptom"))
            elif question_type == "disease_cause":
                # 查询疾病的病因
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "disease_acompany":
                # 查询疾病的并发症
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "disease_not_food":
                # 查询疾病的忌吃食品
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "disease_do_food":
                # 查询疾病的宜吃食品
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "food_not_disease":
                # 查询忌吃某食品的疾病
                sql = self.sql_transfer(question_type, entity_dict.get("food"))
            elif question_type == "food_do_disease":
                # 查询宜吃某食品的疾病
                sql = self.sql_transfer(question_type, entity_dict.get("food"))
            elif question_type == "disease_food":
                # 查询疾病的推荐食品
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "disease_drug":
                # 查询疾病的推荐药品
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "drug_disease":
                # 查询药品治疗的疾病
                sql = self.sql_transfer(question_type, entity_dict.get("drug"))
            elif question_type == "disease_check":
                # 查询疾病需要的检查项目
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "check_disease":
                # 查询检查项目对应的疾病
                sql = self.sql_transfer(question_type, entity_dict.get("check"))
            elif question_type == "disease_prevent":
                # 查询疾病的预防措施
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "disease_lasttime":
                # 查询疾病的持续时间/疗程
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "disease_cureway":
                # 查询疾病的治疗方式
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "disease_cureprob":
                # 查询疾病的治愈概率
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "disease_easyget":
                # 查询疾病的易感人群
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))
            elif question_type == "disease_desc":
                # 查询疾病的描述信息
                sql = self.sql_transfer(question_type, entity_dict.get("disease"))

            # 如果生成了有效的查询语句，则添加到结果列表
            if sql:
                sql_["sql"] = sql
                sqls.append(sql_)

        return sqls

    def sql_transfer(self, question_type, entities):
        """
        根据问题类型和实体列表，生成对应的 Cypher 查询语句
        参数:
            question_type: 问题类型（如'disease_symptom', 'disease_cause'等）
            entities: 实体名称列表（如['感冒', '发烧']）
        返回:
            sql: Cypher 查询语句列表
        """
        # 如果没有实体，则返回空列表
        if not entities:
            return []

        sql = []

        # ========== 查询疾病相关信息 ==========
        # 查询疾病有哪些症状
        if question_type == "disease_symptom":
            sql = [
                "MATCH (m:Disease)-[r:has_symptom]->(n:Symptom) "
                "where m.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]

        # 查询疾病建议吃的东西
        elif question_type == "disease_food":
            sql = [
                "MATCH (m:Disease)-[r:recommand_eat]->(n:Food) "
                "where m.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]

        # 查询疾病常用药品和推荐药品
        elif question_type == "disease_drug":
            # 查询常用药品
            sql1 = [
                "MATCH (m:Disease)-[r:command_drug]->(n:Drug) "
                "where m.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]
            # 查询推荐药品
            sql2 = [
                "MATCH (m:Disease)-[r:recommand_drug]->(n:Drug) "
                "where m.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]
            sql = sql1 + sql2

        # 查询疾病的防御措施（属性查询）
        elif question_type == "disease_prevent":
            sql = [
                "MATCH (m:Disease) where m.name = '{0}' "
                "return m.name, m.prevent".format(i)
                for i in entities
            ]

        # 查询疾病的原因（属性查询）
        elif question_type == "disease_cause":
            sql = [
                "MATCH (m:Disease) where m.name = '{0}' "
                "return m.name, m.cause".format(i)
                for i in entities
            ]

        # 查询疾病的持续时间/疗程（属性查询）
        elif question_type == "disease_lasttime":
            sql = [
                "MATCH (m:Disease) where m.name = '{0}' "
                "return m.name, m.cure_lasttime".format(i)
                for i in entities
            ]

        # 查询疾病的治愈概率（属性查询）
        elif question_type == "disease_cureprob":
            sql = [
                "MATCH (m:Disease) where m.name = '{0}' "
                "return m.name, m.cured_prob".format(i)
                for i in entities
            ]

        # 查询疾病的治疗方式（属性查询）
        elif question_type == "disease_cureway":
            sql = [
                "MATCH (m:Disease) where m.name = '{0}' "
                "return m.name, m.cure_way".format(i)
                for i in entities
            ]

        # 查询疾病的易发人群（属性查询）
        elif question_type == "disease_easyget":
            sql = [
                "MATCH (m:Disease) where m.name = '{0}' "
                "return m.name, m.easy_get".format(i)
                for i in entities
            ]

        # 查询疾病的相关介绍/描述（属性查询）
        elif question_type == "disease_desc":
            sql = [
                "MATCH (m:Disease) where m.name = '{0}' "
                "return m.name, m.desc".format(i)
                for i in entities
            ]

        # ========== 查询症状对应的疾病 ==========
        elif question_type == "symptom_disease":
            sql = [
                "MATCH (m:Disease)-[r:has_symptom]->(n:Symptom) "
                "where n.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]

        # ========== 查询疾病的并发症 ==========
        elif question_type == "disease_acompany":
            # 正向查询：已知疾病查并发症
            sql1 = [
                "MATCH (m:Disease)-[r:acompany_with]->(n:Disease) "
                "where m.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]
            # 反向查询：已知疾病查哪些疾病会并发它
            sql2 = [
                "MATCH (m:Disease)-[r:acompany_with]->(n:Disease) "
                "where n.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]
            sql = sql1 + sql2

        # ========== 查询疾病的忌口食品 ==========
        elif question_type == "disease_not_food":
            sql = [
                "MATCH (m:Disease)-[r:no_eat]->(n:Food) "
                "where m.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]

        # ========== 查询疾病建议吃的东西 ==========
        elif question_type == "disease_do_food":
            sql = [
                "MATCH (m:Disease)-[r:do_eat]->(n:Food) "
                "where m.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]

        # ========== 已知忌口食品查疾病 ==========
        elif question_type == "food_not_disease":
            sql = [
                "MATCH (m:Disease)-[r:no_eat]->(n:Food) "
                "where n.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]

        # ========== 已知推荐食品查疾病 ==========
        elif question_type == "food_do_disease":
            sql = [
                "MATCH (m:Disease)-[r:do_eat]->(n:Food) "
                "where n.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]

        # ========== 已知药品查询能够治疗的疾病 ==========
        elif question_type == "drug_disease":
            # 查询常用药品对应的疾病
            sql1 = [
                "MATCH (m:Disease)-[r:command_drug]->(n:Drug) "
                "where n.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]
            # 查询推荐药品对应的疾病
            sql2 = [
                "MATCH (m:Disease)-[r:recommand_drug]->(n:Drug) "
                "where n.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]
            sql = sql1 + sql2

        # ========== 查询疾病应该进行的检查 ==========
        elif question_type == "disease_check":
            sql = [
                "MATCH (m:Disease)-[r:need_check]->(n:Check) "
                "where m.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]

        # ========== 已知检查项目查询疾病 ==========
        elif question_type == "check_disease":
            sql = [
                "MATCH (m:Disease)-[r:need_check]->(n:Check) "
                "where n.name = '{0}' return m.name, r.name, n.name".format(i)
                for i in entities
            ]

        return sql


if __name__ == "__main__":
    # 初始化问句解析器
    qp = QuestionParser()
    print(qp)
