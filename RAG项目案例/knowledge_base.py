"""
知识库
"""
import os
import config_data
import hashlib
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime


def check_md5(md5_str: str) -> bool:
    """检查传入的md5字符串是否已经被处理过了
        :return False(md5未处理过) True（已处理过）
    """

    if not os.path.exists(config_data.md5_path):
        # if进入表示文件不存在，没有处理过这个md5
        open(config_data.md5_path, 'w', encoding='utf-8').close()
        return False
    else:
        for line in open(config_data.md5_path, 'r', encoding='utf-8').readlines():
            line = line.strip()  # 处理字符串前后的空格和回车
            if line == md5_str:
                return True  # 已处理过

        return False


def save_md5(md5_str: str) -> None:
    """将传入的md5字符串，记录到文件内保存"""
    with open(config_data.md5_path, 'w', encoding='utf-8') as f:
        f.write(md5_str + '\n')


def get_string_md5(input_str: str, encoding='utf-8'):
    """将传入的字符串转化为md5字符串"""
    # input_md5 = hashlib.md5(input_str.encode('utf-8')).hexdigest()
    str_bytes = input_str.encode(encoding=encoding)  # 将字符串转换未bytes字节数组

    # 创建md5对象
    md5_obj = hashlib.md5()  # 得到md5对象
    md5_obj.update(str_bytes)  # 更新内容（传入即将要转换的字节数组）
    md5_str = md5_obj.hexdigest()  # 得到md5的十六进制字符串

    return md5_str


class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(config_data.persist_directory, exist_ok=True)
        self.chroma = Chroma(
            collection_name=config_data.collection_name,  # 数据库表名
            embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),
            persist_directory=config_data.persist_directory  # 数据库本地存储文件夹
        )  # 向量存储的实例 Chroma向量库对象
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config_data.chunk_size,  # 分割后的文本段最大长度
            chunk_overlap=config_data.chunk_overlap,  # 连续文本段之间的字符重叠数量
            separators=config_data.separators,  # 自然段落划分的符号
            length_function=len  # 使用Python自带的len函数做长度统计的依据
        )  # 文本分割器的对象

    def upload_by_str(self, data: str, filename):
        """将传入的字符串，进行向量化，存入向量数据库中"""
        # 先得到传入字符串的md5值
        md5_hex = get_string_md5(data)

        if check_md5(md5_hex):
            return "[跳过]内容已经存在知识库中"

        if len(data) > config_data.max_split_char_number:
            knowledge_chunks: list[str] = self.spliter.split_text(data)
        else:
            knowledge_chunks: list[str] = [data]

        metadatas = {   # 元数据
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": "HaiWen"
        }

        self.chroma.add_texts(  # 内容就加载到向量库中
            # iterable -> list \ tuple
            knowledge_chunks,
            metadatas=[metadatas for _ in knowledge_chunks],
        )

        save_md5(md5_hex)
        return "[成功]内容已经成功载入向量库"


if __name__ == '__main__':
    res = get_string_md5("李海文")
    print(res)
    save_md5(res)
    print(check_md5(res))
