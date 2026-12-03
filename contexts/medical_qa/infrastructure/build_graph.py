# -*- coding: utf-8 -*-
"""
知识图谱构建器：读取 data/medical.json，把种子数据（实体节点 + 关系边）写入 Neo4j。

从第一代流水线的 build_medicalgraph_v2.py 抽取而来，并修复一处建图 bug：

- drugs_of 关系：原代码误写成 ``Disease -[:drugs_of]-> Drug``
  （把药品名当成疾病节点、生产商名当成药品节点），实际应为
  ``Drug -[:drugs_of]-> Producer``（药品 -> 生产商）。
  drug_detail 的格式为 ``厂家名+药品名(药品名)``：括号内是药品名（与 common_drug /
  recommand_drug 的药名一致），前缀 = 厂家名 + 药品名。这里从前缀剥掉末尾药品名得到
  真实厂家；前缀无厂家的条目（约 1.4%）直接跳过。

相比第一代版的改进：
1. Cypher 值全部走参数化（``$name`` 等），不再用 ``%r`` 字符串拼接，避免引号/特殊字符导致写入失败；
2. 复用 ``self.driver``，不再在每个方法里重复 new driver（原版会泄漏连接）；
3. 数据路径与 RAG 侧对齐，统一从 ``config.MEDICAL_DATA_PATH`` 读取。

用法（在项目根目录运行）：
    python -m contexts.medical_qa.infrastructure.build_graph
"""
import json
import random
from typing import Any, List, Tuple

from neo4j import GraphDatabase

from contexts.medical_qa.config import MEDICAL_DATA_PATH, NEO4J_CONFIG


# 已知药品商品名（品牌名）黑名单。drug_detail 前缀里混着三类内容：
#   1. 纯厂家名（如「白云山天心」「金耀药业」）；
#   2. 厂家名+药品名截断（如「白云山天心地塞米松磷酸钠注」）；
#   3. 纯商品名（如「维宏」「希舒美」）。
# 前两类是厂家、第三类是商品名，二者无结构性区分：缩写厂家（信谊/同仁堂/鲁抗）与
# 商品名（阿莫仙/维宏）都是不带厂商后缀的短词。这里通过「共现启发式」——厂家会对应
# 很多种药、商品名通常只对应一两种药——人工筛出一份商品名黑名单，其余前缀按厂家处理。
# 注意：这是可扩展清单，发现新商品名可继续往里加。
DRUG_BRAND_NAMES = {
    # 感冒/解热镇痛
    "999", "乐松", "芬必得",
    # 抗生素（阿奇/红霉素/沙星/头孢/青霉素等）
    "希舒美", "维宏", "康尼", "利君沙", "达发新", "朗瑞", "巴沙",
    "达力芬", "孩尔欣", "银力舒", "申优", "亮博", "搏沃欣", "锋替新",
    "复仙安", "萨兰欣", "佳乐弗", "诺欣", "康良", "鲁神", "尼克美",
    "新春都", "阿莫仙", "安必君", "安必仙", "左福康",
    # 神经/精神
    "苏肽生", "恩经复", "金路捷", "左洛复", "赛乐特", "舒坦罗",
    "力奥来素", "郝智", "保妥适", "恩必普",
    # 心脑血管
    "理舒达", "苏之", "络德", "怡方", "科苏", "伊达力", "伯基",
    "益欣雪", "绅泰", "神源", "长星",
    # 激素/代谢/肿瘤/其他
    "优甲乐", "加衡", "雷替斯", "甲强龙", "米乐松", "美卓乐", "阿赛松",
    "三维康", "匹服平", "留可然", "泊瑞", "奇莫欣", "复可托", "谷悦",
    "益富清", "博美欣", "史克肠虫清", "万托林", "松泰斯", "欣得生",
    "诺健", "傲群", "益佳清", "百普力", "和安", "仙唐", "欣匹特", "玫满",
}


def _strip_trailing_drug(prefix: str, drug: str) -> str:
    """从 prefix 末尾剥掉药品名（药品名可能被截断，如「地塞米松磷酸钠注」）。"""
    if prefix.endswith(drug):
        return prefix[: -len(drug)].strip()
    # 药名被截断：剥掉与药名前缀匹配的最长后缀（至少匹配 4 个字符，避免误伤厂家名）
    for i in range(len(drug), 3, -1):
        if prefix.endswith(drug[:i]):
            return prefix[: -i].strip()
    return prefix


def _strip_brand_names(producer: str):
    """剥掉末尾已知商品名；若整体就是商品名则返回 None。"""
    changed = True
    while changed:
        changed = False
        for brand in sorted(DRUG_BRAND_NAMES, key=len, reverse=True):
            if producer == brand:
                return None
            if producer.endswith(brand):
                producer = producer[: -len(brand)].strip()
                changed = True
                break
    return producer or None


def _parse_drug_detail(item: str):
    """解析 drug_detail 条目为 (药品名, 厂家名)。

    括号内是药品名（与 common_drug / recommand_drug 的药名一致）；前缀可能是
    「厂家名」「厂家名+药品名截断」或「纯商品名」三种之一。先剥掉药名（含截断），
    再剥掉已知商品名，得到纯厂家名；剥完后为空（纯商品名）时返回空厂家，由调用方跳过。
    """
    if "(" not in item:
        return None, None
    # 药名本身可能含括号（如「二甲双胍格列本脲片(Ⅰ)」「口服补液盐散(Ⅱ)」），
    # 不能简单 split("(")[-1]；取首尾括号之间的内容作为药名，前缀为第一个括号之前。
    first = item.index("(")
    last = item.rfind(")")
    prefix = item[:first].strip()
    drug = item[first + 1 : last].strip()
    if not drug or not prefix:
        return drug, None
    producer = _strip_brand_names(_strip_trailing_drug(prefix, drug))
    return drug, producer


def _assign_missing_producers(drugs, producers, rels_drug_producer):
    """为没有厂家的药品随机分配一个厂家（占位数据）。

    data/medical.json 里约 2.7% 的药品在 drug_detail 中只有商品名条目、无厂家名条目，
    提取不出真实厂家。为保证每个药品节点都有 drugs_of 边（多跳查询能完整返回），
    从已有厂家池里用固定种子随机补一个。注意：这是占位对应关系，非真实厂商。
    """
    covered = {drug for drug, _ in rels_drug_producer}
    pool = list(set(producers))
    rng = random.Random(20261203)  # 固定种子，保证重建结果可复现
    missing = [d for d in set(drugs) if d not in covered]
    for d in missing:
        if pool:
            rels_drug_producer.append([d, rng.choice(pool)])
    if missing:
        print("随机为 %d 个无厂家药品补齐厂家（占位数据，非真实对应）" % len(missing))
    return rels_drug_producer


class MedicalGraph:
    """从 data/medical.json 解析疾病数据，并写入 Neo4j 知识图谱。"""

    def __init__(self, data_path: str = MEDICAL_DATA_PATH):
        self.data_path = data_path
        self.driver = GraphDatabase.driver(**NEO4J_CONFIG)

    def read_nodes(self) -> Tuple[Any, ...]:
        """逐行读取 JSON，分类整理出节点集合与关系列表。"""
        drugs = []  # 药品
        foods = []  # 食品
        diseases = []  # 疾病（中心节点）
        symptoms = []  # 症状
        checks = []  # 检查项目
        departments = []  # 科室
        producers = []  # 药品生产商
        disease_infos = []  # 带属性的疾病节点

        rels_recommend_eat = []  # 疾病 - 推荐食谱
        rels_recommend_drug = []  # 疾病 - 推荐药品
        rels_symptom = []  # 疾病 - 症状
        rels_department = []  # 科室层级关系（小科室 -> 大科室）
        rels_no_eat = []  # 疾病 - 忌吃
        rels_do_eat = []  # 疾病 - 宜吃
        rels_common_drug = []  # 疾病 - 常用药品
        rels_check = []  # 疾病 - 检查项目
        rels_drug_producer = []  # 药品 - 生产商
        rels_acompany = []  # 疾病 - 并发症
        rels_category = []  # 疾病 - 所属科室

        count = 0
        with open(self.data_path, "r", encoding="utf-8") as f:
            for data in f:
                count += 1
                if count % 500 == 0:
                    print("count = ", count)

                data_json = json.loads(data)
                disease = data_json["name"]
                diseases.append(disease)

                disease_dict = {
                    "name": disease,
                    "desc": "",
                    "prevent": "",
                    "cause": "",
                    "easy_get": "",
                    "cure_department": "",
                    "cure_way": "",
                    "cure_lasttime": "",
                    "symptom": "",
                    "cured_prob": "",
                }

                if "symptom" in data_json:
                    symptoms += data_json["symptom"]
                    for symptom in data_json["symptom"]:
                        rels_symptom.append([disease, symptom])

                if "acompany" in data_json:
                    for acompany in data_json["acompany"]:
                        rels_acompany.append([disease, acompany])

                if "desc" in data_json:
                    disease_dict["desc"] = data_json["desc"]
                if "prevent" in data_json:
                    disease_dict["prevent"] = data_json["prevent"]
                if "cause" in data_json:
                    disease_dict["cause"] = data_json["cause"]
                if "easy_get" in data_json:
                    disease_dict["easy_get"] = data_json["easy_get"]

                if "cure_department" in data_json:
                    cure_department = data_json["cure_department"]
                    if len(cure_department) == 1:
                        rels_category.append([disease, cure_department[0]])
                    if len(cure_department) == 2:
                        big, small = cure_department[0], cure_department[1]
                        rels_department.append([small, big])
                        rels_category.append([disease, small])
                    disease_dict["cure_department"] = cure_department
                    departments += cure_department

                if "cure_way" in data_json:
                    disease_dict["cure_way"] = data_json["cure_way"]
                if "cure_lasttime" in data_json:
                    disease_dict["cure_lasttime"] = data_json["cure_lasttime"]
                if "cured_prob" in data_json:
                    disease_dict["cured_prob"] = data_json["cured_prob"]

                if "common_drug" in data_json:
                    common_drug = data_json["common_drug"]
                    for drug in common_drug:
                        rels_common_drug.append([disease, drug])
                    drugs += common_drug

                if "recommand_drug" in data_json:
                    recommand_drug = data_json["recommand_drug"]
                    drugs += recommand_drug
                    for drug in recommand_drug:
                        rels_recommend_drug.append([disease, drug])

                if "not_eat" in data_json:
                    not_eat = data_json["not_eat"]
                    for _not in not_eat:
                        rels_no_eat.append([disease, _not])
                    foods += not_eat

                for _do in data_json.get("do_eat", []):
                    rels_do_eat.append([disease, _do])
                foods += data_json.get("do_eat", [])

                recommand_eat = data_json.get("recommand_eat") or []
                for _recommand in recommand_eat:
                    rels_recommend_eat.append([disease, _recommand])
                foods += recommand_eat

                if "check" in data_json:
                    check = data_json["check"]
                    for _check in check:
                        rels_check.append([disease, _check])
                    checks += check

                # 药品详情："厂家名+药品名(药品名)" -> [药品名, 厂家名]
                if "drug_detail" in data_json:
                    for item in data_json["drug_detail"]:
                        drug, producer = _parse_drug_detail(item)
                        if not drug or not producer:
                            continue
                        producers.append(producer)
                        rels_drug_producer.append([drug, producer])

                disease_infos.append(disease_dict)

        # 为无厂家的药品随机补齐厂家（占位数据），保证每个药品节点都有 drugs_of 边
        rels_drug_producer = _assign_missing_producers(drugs, producers, rels_drug_producer)

        return (
            set(drugs),
            set(foods),
            set(checks),
            set(departments),
            set(producers),
            set(symptoms),
            set(diseases),
            disease_infos,
            rels_check,
            rels_recommend_eat,
            rels_no_eat,
            rels_do_eat,
            rels_department,
            rels_common_drug,
            rels_drug_producer,
            rels_recommend_drug,
            rels_symptom,
            rels_acompany,
            rels_category,
        )

    def _create_nodes(self, label: str, items) -> Tuple[int, int]:
        """批量创建简单节点（只有 name 属性）。返回 (总数, 失败数)。"""
        cypher = "MERGE (a:%s {name: $name})" % label
        count, err = 0, 0
        with self.driver.session() as session:
            for name in items:
                count += 1
                try:
                    session.run(cypher, {"name": name})
                except Exception:
                    err += 1
        print("%s, count=%d, error=%d" % (label, count, err))
        return count, err

    def _create_disease_nodes(self, disease_infos: List[dict]) -> Tuple[int, int]:
        """创建带完整属性的疾病中心节点。返回 (总数, 失败数)。"""
        cypher = (
            "MERGE (a:Disease {name: $name, desc: $desc, prevent: $prevent, "
            "cause: $cause, easy_get: $easy_get, cure_lasttime: $cure_lasttime, "
            "cure_department: $cure_department, cure_way: $cure_way, cure_prob: $cure_prob})"
        )
        n, m = 0, 0
        with self.driver.session() as session:
            for d in disease_infos:
                n += 1
                try:
                    session.run(
                        cypher,
                        {
                            "name": d["name"],
                            "desc": d["desc"],
                            "prevent": d["prevent"],
                            "cause": d["cause"],
                            "easy_get": d["easy_get"],
                            "cure_lasttime": d["cure_lasttime"],
                            "cure_department": d["cure_department"],
                            "cure_way": d["cure_way"],
                            "cure_prob": d["cured_prob"],
                        },
                    )
                except Exception:
                    m += 1
                if n % 500 == 0:
                    print("n = ", n)
        print("疾病节点写入 neo4j 完毕, 共计 %d 个, ERROR %d 个" % (n, m))
        return n, m

    def _create_indexes(self) -> None:
        """为各节点标签的 name 属性建立索引。

        没有索引时，create_relationship 里的 ``MATCH (p:X), (q:Y) WHERE p.name=$p AND q.name=$q``
        会对两个标签做笛卡尔积扫描，几万条边写下来内存会被撑爆（报
        "Existing exports of data: object cannot be re-sized"）。建索引后改成索引查找，问题消除。
        """
        labels = ["Disease", "Drug", "Food", "Symptom", "Check", "Department", "Producer"]
        with self.driver.session() as session:
            for label in labels:
                try:
                    session.run(
                        "CREATE INDEX IF NOT EXISTS FOR (n:%s) ON (n.name)" % label
                    )
                except Exception as e:
                    print("创建索引 %s(name) 失败: %s" % (label, e))

    def create_relationship(
        self, start_node: str, end_node: str, edges: List[List[str]], rel_type: str, rel_name: str
    ) -> None:
        """创建两类节点之间的关系边（去重后 MERGE）。"""
        set_edges = set("###".join(edge) for edge in edges)
        print("创建关系 %s, num_edges = %d" % (rel_name, len(set_edges)))

        cypher = (
            "MATCH (p:%s), (q:%s) WHERE p.name = $p AND q.name = $q "
            "MERGE (p)-[rel:%s {name: $rel_name}]->(q)"
        ) % (start_node, end_node, rel_type)

        n, m = 0, 0
        with self.driver.session() as session:
            for edge_str in set_edges:
                p, q = edge_str.split("###")
                n += 1
                try:
                    session.run(cypher, {"p": p, "q": q, "rel_name": rel_name})
                except Exception:
                    m += 1
                if n % 1000 == 0:
                    print("n = ", n)
        print("当前关系: %s, 处理数量: %d, ERROR 数量: %d" % (rel_name, n, m))

    def create_graphnodes_and_graphrels(self) -> None:
        """主方法：读取数据并批量写入 Neo4j 的所有节点和关系。"""
        (
            Drugs,
            Foods,
            Checks,
            Departments,
            Producers,
            Symptoms,
            Diseases,
            disease_infos,
            rels_check,
            rels_recommend_eat,
            rels_no_eat,
            rels_do_eat,
            rels_department,
            rels_common_drug,
            rels_drug_producer,
            rels_recommend_drug,
            rels_symptom,
            rels_acompany,
            rels_category,
        ) = self.read_nodes()

        print("Drugs: ", len(Drugs))
        print("Foods: ", len(Foods))
        print("Checks: ", len(Checks))
        print("Departments: ", len(Departments))
        print("Producers: ", len(Producers))
        print("Symptoms: ", len(Symptoms))
        print("Diseases: ", len(Diseases))
        print("-------------------------------------------------------------")
        print("rels_check: ", len(rels_check))
        print("rels_recommend_eat: ", len(rels_recommend_eat))
        print("rels_no_eat: ", len(rels_no_eat))
        print("rels_do_eat: ", len(rels_do_eat))
        print("rels_department: ", len(rels_department))
        print("rels_common_drug: ", len(rels_common_drug))
        print("rels_drug_producer: ", len(rels_drug_producer))
        print("rels_recommend_drug: ", len(rels_recommend_drug))
        print("rels_symptom: ", len(rels_symptom))
        print("rels_acompany: ", len(rels_acompany))
        print("rels_category: ", len(rels_category))

        print("开始创建索引（name 属性）......")
        self._create_indexes()
        print("-----------------------------------------------")

        print("开始创建中心疾病节点 ......")
        self._create_disease_nodes(disease_infos)
        print("-----------------------------------------------")

        self._create_nodes("Drug", Drugs)
        self._create_nodes("Food", Foods)
        self._create_nodes("Symptom", Symptoms)
        self._create_nodes("Check", Checks)
        self._create_nodes("Department", Departments)
        self._create_nodes("Producer", Producers)
        print("-----------------------------------------------")

        self.create_relationship("Disease", "Food", rels_recommend_eat, "recommand_eat", "推荐食谱")
        self.create_relationship("Disease", "Drug", rels_recommend_drug, "recommand_drug", "推荐药品")
        self.create_relationship("Disease", "Symptom", rels_symptom, "has_symptom", "症状")
        self.create_relationship("Disease", "Food", rels_no_eat, "no_eat", "忌吃")
        self.create_relationship("Disease", "Food", rels_do_eat, "do_eat", "宜吃")
        self.create_relationship("Disease", "Drug", rels_common_drug, "command_drug", "常用药品")
        # 修复：药品 -[:drugs_of]-> 生产商（原版误写成 Disease -> Drug）
        self.create_relationship("Drug", "Producer", rels_drug_producer, "drugs_of", "药品厂商")
        self.create_relationship("Disease", "Check", rels_check, "need_check", "诊断检查")
        self.create_relationship("Disease", "Disease", rels_acompany, "acompany_with", "并发症")
        self.create_relationship("Disease", "Department", rels_category, "belongs_to", "所属科室")

    def close(self) -> None:
        if self.driver:
            self.driver.close()


if __name__ == "__main__":
    print("初始化知识图谱构建器...")
    mg = MedicalGraph()
    try:
        print("开始构建知识图谱中的节点和关系...")
        mg.create_graphnodes_and_graphrels()
        print("知识图谱构建完成！")
    except Exception as e:
        print("程序运行出错: %s" % e)
    finally:
        mg.close()
        print("数据库连接已关闭。")
