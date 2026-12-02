# 导入 hashlib 模块：用于计算哈希值（可以理解为给文本生成一个指纹）
import hashlib

# 导入 json 模块：用于处理 JSON 数据
# 注意：当前这段代码暂时没有用到 json
import json


# 定义一个函数：根据用户的问题，生成一个缓存 Key（缓存键）
# question: str 表示 question 应该是字符串
# -> str 表示这个函数最终会返回一个字符串
def exact_cache_key(question: str) -> str:
    # 第一步：规范化用户的问题
    # strip()：去掉字符串开头和结尾的空白字符
    # split()：按照空白字符拆分字符串，连续空白会被合并处理
    # " ".join(...)：用一个空格重新连接拆分后的内容
    # 目的：避免因为多打几个空格，导致生成不同的缓存 Key
    # 去掉首尾空格，并把中间连续的空格合并成一个。例如："  你好   世界  " 变成 "你好 世界"。
    normalized = " ".join(question.strip().split())

    # 第二步：把规范化后的字符串转换成字节
    # encode()：因为 hashlib 的哈希计算需要字节数据
    # hashlib.sha256(...)：使用 SHA-256 算法计算哈希值
    # hexdigest()：把哈希值转换成十六进制字符串，便于保存和使用
    # 最终 digest 是一个通常长度为 64 个字符的字符串
    digest = hashlib.sha256(normalized.encode()).hexdigest()

    # 第三步：生成最终的缓存 Key
    # f"..." 是 Python 的格式化字符串
    # {digest} 会被替换成上一步生成的哈希字符串
    # agent:exact: 是人为约定的前缀，用于区分这类缓存键
    # return 表示把生成的 Key 返回给调用者
    return f"agent:exact:{digest}"


print(exact_cache_key("深圳今天的天气怎么样"))
