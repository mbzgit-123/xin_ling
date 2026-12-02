import os
import ahocorasick
import time

from contexts.medical_qa.fallback._common import PROJECT_ROOT


class QuestionClassifier:
    """
    医疗问句分类器
    功能：识别用户问题中的医疗实体（疾病、药品、食品等），并根据疑问词判断问题类型
    """

    def __init__(self):
        # 词典位于项目根目录 dict/ 下
        cur_dir = PROJECT_ROOT

        # 定义各类词典文件路径
        self.disease_path = os.path.join(cur_dir, "dict/disease.txt")
        self.department_path = os.path.join(cur_dir, "dict/department.txt")
        self.check_path = os.path.join(cur_dir, "dict/check.txt")
        self.drug_path = os.path.join(cur_dir, "dict/drug.txt")
        self.food_path = os.path.join(cur_dir, "dict/food.txt")
        self.symptom_path = os.path.join(cur_dir, "dict/symptom.txt")
        self.producer_path = os.path.join(cur_dir, "dict/producer.txt")
        self.deny_path = os.path.join(cur_dir, "dict/deny.txt")

        # 加载各类特征词词典
        self.disease_words = [i.strip() for i in open(self.disease_path, encoding='utf-8') if i.strip()]
        self.drug_words = [i.strip() for i in open(self.drug_path, encoding='utf-8') if i.strip()]
        self.food_words = [i.strip() for i in open(self.food_path, encoding='utf-8') if i.strip()]
        self.symptom_words = [i.strip() for i in open(self.symptom_path, encoding='utf-8') if i.strip()]
        self.department_words = [
            i.strip() for i in open(self.department_path, encoding='utf-8') if i.strip()
        ]
        self.check_words = [i.strip() for i in open(self.check_path, encoding='utf-8') if i.strip()]
        self.producer_words = [i.strip() for i in open(self.producer_path, encoding='utf-8') if i.strip()]

        # 合并所有领域关键词，用于快速匹配
        self.region_words = set(
            self.disease_words
            + self.drug_words
            + self.food_words
            + self.symptom_words
            + self.department_words
            + self.check_words
            + self.producer_words
        )

        # 加载否定词词典（用于区分"宜吃"和"忌吃"）
        self.deny_words = [i.strip() for i in open(self.deny_path, encoding='utf-8') if i.strip()]

        # 构建 Aho-Corasick 自动机，加速多模式字符串匹配
        self.region_tree = self.build_actree(list(self.region_words))

        # 构建关键词到节点类型的映射字典
        self.wdtype_dict = self.build_wdtype_dict()

        # 定义各类问句的疑问特征词
        # 症状查询相关疑问词
        self.symptom_request = ["症状", "表征", "现象", "症候", "表现"]

        # 食品饮食相关疑问词
        self.food_request = [
            "饮食",
            "饮用",
            "吃",
            "食",
            "伙食",
            "膳食",
            "喝",
            "菜",
            "忌口",
            "补品",
            "保健品",
            "食谱",
            "菜谱",
            "食用",
            "食物",
        ]

        # 药品相关疑问词
        self.drug_request = ["药", "药品", "用药", "胶囊", "口服液", "炎片"]

        # 病因查询相关疑问词
        self.cause_request = [
            "原因",
            "成因",
            "为什么",
            "怎么会",
            "怎样才",
            "咋样才",
            "怎样会",
            "如何会",
            "为啥",
            "为何",
            "如何才会",
            "怎么才会",
            "会导致",
            "会造成",
        ]

        # 并发症查询相关疑问词
        self.acompany_request = [
            "并发症",
            "并发",
            "一起发生",
            "一并发生",
            "一起出现",
            "一并出现",
            "一同发生",
            "一同出现",
            "伴随发生",
            "伴随",
            "共现",
        ]

        # 预防相关疑问词
        self.prevent_request = [
            "预防",
            "防范",
            "抵制",
            "抵御",
            "防止",
            "躲避",
            "逃避",
            "避开",
            "免得",
            "逃开",
            "避开",
            "避掉",
            "躲开",
            "躲掉",
            "绕开",
            "怎样才能不",
            "怎么才能不",
            "咋样才能不",
            "咋才能不",
            "如何才能不",
            "怎样才不",
            "怎么才不",
            "咋样才不",
            "咋才不",
            "如何才不",
            "怎样才可以不",
            "怎么才可以不",
            "咋样才可以不",
            "咋才可以不",
            "如何可以不",
            "怎样才可不",
            "怎么才可不",
            "咋样才可不",
            "咋才可不",
            "如何可不",
        ]

        # 持续时间/疗程相关疑问词
        self.lasttime_request = [
            "周期",
            "痊愈期",
            "康复",
            "恢复",
            "缓解",
            "摆脱",
            "控制",
            "稳定",
            "持续",
            "最佳",
            "何时",
            "多久",
            "多长时间",
            "多少时间",
            "几天",
            "几年",
            "多少天",
            "多少小时",
            "几个小时",
            "多少年",
        ]

        # 治疗方式相关疑问词
        self.cureway_request = [
            "怎么治疗",
            "如何医治",
            "怎么医治",
            "怎么治",
            "怎么医",
            "如何治",
            "医治方式",
            "疗法",
            "咋治",
            "怎么办",
            "咋办",
            "咋治",
        ]

        # 治愈概率相关疑问词
        self.cureprob_request = [
            "多大概率能治好",
            "多大几率能治好",
            "治好希望大么",
            "几率",
            "几成",
            "比例",
            "可能性",
            "能治",
            "可治",
            "可以治",
            "可以医",
        ]

        # 检查项目相关疑问词
        self.check_request = ["检查", "检查项目", "查出", "检查", "测出", "试出"]

        # 治疗用途相关疑问词
        self.cure_request = [
            "治疗什么",
            "治啥",
            "治疗措施",
            "策略",
            "辅助治疗",
            "治疗",
            "治疗啥",
            "医治啥",
            "治愈啥",
            "主治啥",
            "主治什么",
            "有什么用",
            "有何用",
            "用处",
            "用途",
            "有什么好处",
            "有什么益处",
            "有何益处",
            "用来",
            "用来做啥",
            "用来作甚",
            "需要",
            "要",
        ]

        # 易感人群相关疑问词
        self.easyget_request = [
            "易感人群",
            "容易感染",
            "易发人群",
            "什么人",
            "哪些人",
            "感染",
            "染上",
            "得上",
        ]

        # 科室归属相关疑问词
        self.belong_request = ["属于什么科", "属于", "什么科", "科室", "哪个科"]

        print("model init finished......")

    def classify(self, question):
        """
        问句分类主函数

        参数:
            question: 用户输入的问题字符串

        返回:
            data: 包含识别出的医疗实体和问题类型的字典
                - args: 识别出的医疗实体及其类型
                - question_types: 问题类型列表
        """
        data = {}

        # 识别问句中的医疗实体
        medical_dict = self.check_medical(question)
        if not medical_dict:
            return {}

        data["args"] = medical_dict

        # 收集问句中所有实体的类型
        types = []
        for type_ in medical_dict.values():
            types += type_

        question_type = "others"
        question_types = []

        # ========== 症状相关分类 ==========
        # 查询疾病的症状
        if self.check_word_in_sentence(self.symptom_request, question) and (
            "disease" in types
        ):
            question_type = "disease_symptom"
            question_types.append(question_type)

        # 查询症状对应的疾病
        if self.check_word_in_sentence(self.symptom_request, question) and (
            "symptom" in types
        ):
            question_type = "symptom_disease"
            question_types.append(question_type)

        # ========== 病因查询 ==========
        if self.check_word_in_sentence(self.cause_request, question) and (
            "disease" in types
        ):
            question_type = "disease_cause"
            question_types.append(question_type)

        # ========== 并发症查询 ==========
        if self.check_word_in_sentence(self.acompany_request, question) and (
            "disease" in types
        ):
            question_type = "disease_acompany"
            question_types.append(question_type)

        # ========== 食品饮食相关分类 ==========
        # 查询疾病宜吃/忌吃的食品
        if (
            self.check_word_in_sentence(self.food_request, question)
            and "disease" in types
        ):
            deny_status = self.check_word_in_sentence(self.deny_words, question)
            if deny_status:
                # 包含否定词，查询忌吃食品
                question_type = "disease_not_food"
            else:
                # 不包含否定词，查询宜吃食品
                question_type = "disease_do_food"
            question_types.append(question_type)

        # 查询食品对应的疾病（宜吃/忌吃）
        if (
            self.check_word_in_sentence(self.food_request + self.cure_request, question)
            and "food" in types
        ):
            deny_status = self.check_word_in_sentence(self.deny_words, question)
            if deny_status:
                question_type = "food_not_disease"
            else:
                question_type = "food_do_disease"
            question_types.append(question_type)

        # ========== 药品相关分类 ==========
        # 查询疾病的推荐药品
        if self.check_word_in_sentence(self.drug_request, question) and (
            "disease" in types
        ):
            question_type = "disease_drug"
            question_types.append(question_type)

        # 查询药品治疗的疾病
        if self.check_word_in_sentence(self.cure_request, question) and "drug" in types:
            question_type = "drug_disease"
            question_types.append(question_type)

        # ========== 检查项目相关分类 ==========
        # 查询疾病需要的检查项目
        if (
            self.check_word_in_sentence(self.check_request, question)
            and "disease" in types
        ):
            question_type = "disease_check"
            question_types.append(question_type)

        # 查询检查项目对应的疾病
        if (
            self.check_word_in_sentence(
                self.check_request + self.cure_request, question
            )
            and "check" in types
        ):
            question_type = "check_disease"
            question_types.append(question_type)

        # ========== 预防相关分类 ==========
        if (
            self.check_word_in_sentence(self.prevent_request, question)
            and "disease" in types
        ):
            question_type = "disease_prevent"
            question_types.append(question_type)

        # ========== 病程周期相关分类 ==========
        if (
            self.check_word_in_sentence(self.lasttime_request, question)
            and "disease" in types
        ):
            question_type = "disease_lasttime"
            question_types.append(question_type)

        # ========== 治疗方式相关分类 ==========
        if (
            self.check_word_in_sentence(self.cureway_request, question)
            and "disease" in types
        ):
            question_type = "disease_cureway"
            question_types.append(question_type)

        # ========== 治愈概率相关分类 ==========
        if (
            self.check_word_in_sentence(self.cureprob_request, question)
            and "disease" in types
        ):
            question_type = "disease_cureprob"
            question_types.append(question_type)

        # ========== 易感人群相关分类 ==========
        if (
            self.check_word_in_sentence(self.easyget_request, question)
            and "disease" in types
        ):
            question_type = "disease_easyget"
            question_types.append(question_type)

        # ========== 默认兜底策略 ==========
        # 如果没有查到疑问词但识别出症状，返回症状对应的疾病
        if question_types == [] and "symptom" in types:
            question_types = ["disease_symptom"]

        # 如果没有查到疑问词但识别出疾病，返回疾病描述信息
        if question_types == [] and "disease" in types:
            question_types = ["disease_desc"]

        # 将问题类型添加到结果字典
        data["question_types"] = question_types
        return data

    def build_wdtype_dict(self):
        """
        构建关键词到节点类型的映射字典
        一个词可能属于多个类型（如某个词既是药品又是食品）

        返回:
            word_dict: {关键词：[类型 1, 类型 2, ...]}
        """
        word_dict = dict()
        for word in self.region_words:
            word_dict[word] = []

            # 检查该词是否属于各类别，一个词可以有多个标签
            if word in self.disease_words:
                word_dict[word].append("disease")
            if word in self.drug_words:
                word_dict[word].append("drug")
            if word in self.food_words:
                word_dict[word].append("food")
            if word in self.symptom_words:
                word_dict[word].append("symptom")
            if word in self.department_words:
                word_dict[word].append("department")
            if word in self.check_words:
                word_dict[word].append("check")
            if word in self.producer_words:
                word_dict[word].append("producer")

        return word_dict

    def build_actree(self, wordlist):
        """
        构建 Aho-Corasick 自动机，用于高效的多模式字符串匹配
        可以在一次扫描中找出文本中所有的关键词

        参数:
            wordlist: 关键词列表

        返回:
            actree: 构建好的自动机对象
        """
        actree = ahocorasick.Automaton()
        for index, word in enumerate(wordlist):
            # 将关键词添加到自动机，值为 (索引，单词) 的元组
            actree.add_word(word, (index, word))
        # 构建失败指针，完成自动机的构建
        actree.make_automaton()
        return actree

    def check_medical(self, question):
        """
        从问句中识别医疗实体关键词

        参数:
            question: 用户输入的问题

        返回:
            final_words: 识别出的医疗实体字典 {实体名：[类型 1, 类型 2...]}
        """
        region_words = []

        # 利用 Aho-Corasick 自动机快速匹配所有关键词
        for i in self.region_tree.iter(question):
            word = i[1][1]
            region_words.append(word)

        # 去除子词（避免重复匹配，如匹配到"感冒"和"重感冒"时，只保留"重感冒"）
        stop_words = []
        for word1 in region_words:
            for word2 in region_words:
                if word1 in word2 and word1 != word2:
                    stop_words.append(word1)

        # 过滤掉子词，保留最长匹配
        final_words = [i for i in region_words if i not in stop_words]

        # 将关键词映射到对应的类型
        final_words = {i: self.wdtype_dict.get(i) for i in final_words}
        return final_words

    def check_word_in_sentence(self, words, sent):
        """
        检查句子中是否包含给定的特征词列表中的任意一个词

        参数:
            words: 特征词列表
            sent: 待检查的句子

        返回:
            True: 如果句子中包含任意一个特征词
            False: 如果句子中不包含任何特征词
        """
        for word in words:
            if word in sent:
                return True
        return False


if __name__ == "__main__":
    # 初始化分类器
    qc = QuestionClassifier()

    # 交互式测试循环
    while True:
        question = input("input an question: ")
        data = qc.classify(question)
        print(data)
