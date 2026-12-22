import os
import sys
import shutil
from pathlib import Path
from typing import List,Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.embeddings import DashScopeEmbeddings
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import LoggerManager
from utils.llms import MODEL_CONFIGS,DEFAULT_LLM_TYPE
from utils.DocParseKit import parse_file_to_documents

logger = LoggerManager.get_logger()
FOLDER_PATH = str(Path(__file__).parent.parent/"data") # 向量化入库的源文件目录
CHROMA_PERSIST_DIR = Path(__file__).parent/"chroma_docs" # 向量化后的数据目录
COLLECTION_NAME = "medical_docs" # 向量化后的医学知识库名称（可以分成多个）
_vector_store:Optional[Chroma] = None

def get_embedding_model():
    """获取嵌入模型实例（使用DashScopeEmbeddings）"""
    config = MODEL_CONFIGS.get(DEFAULT_LLM_TYPE,MODEL_CONFIGS["qwen"])
    return DashScopeEmbeddings(
        model = config["embedding_model"],
        dashscope_api_key = config["api_key"]
    )

def load_and_split_documents() -> List[Document]:
    all_splits = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 50,
        chunk_overlap = 5,
        separators = ["\n","。","：","，"," "]
    )
    for filename in os.listdir(FOLDER_PATH):
        filepath = os.path.join(FOLDER_PATH,filename)
        documents = parse_file_to_documents(filepath)
        splits = text_splitter.split_documents(documents)
        all_splits.extend(splits)
    logger.info(f"数据加载完成，共{len(documents)}个原始文档，分割为{len(splits)}个块")
    return all_splits

def get_vector_store() -> Chroma:
    """获取或创建向量存储（惰性初始化），使用Chroma持久化"""
    global _vector_store
    if _vector_store is not None:
        return _vector_store
    logger.info("正在初始化文本向量存储(Chroma)...")
    splits = load_and_split_documents()
    embeddings_model = get_embedding_model()
    vector_store = Chroma.from_documents(
        documents = splits,
        embedding = embeddings_model,
        persist_directory = str(CHROMA_PERSIST_DIR),
        collection_name = COLLECTION_NAME
    )
    _vector_store = vector_store
    logger.info("数据向量存储初始化完成，持久化目录:{CHROMA_PERSIST_DIR}")
    return vector_store

def retrieve_data(query:str,k:int = 3) -> List[Document]:
    """
        检索与查询相关的医学知识条目
    
        Args:
            query:查询字符串
            k:返回的文档数量
    
        Returns:
            相关医学知识文档列表
        """
    vector_store = get_vector_store()
    docs = vector_store.similarity_search(query,k)
    return docs

def format_docs(docs:list[Document]) -> str:
    """将检索出来的条目排成顺序列表"""
    formatted = []
    for i,doc in enumerate(docs,1):
        content = doc.page_content.strip()
        formatted.append(f"{i}.{content}")
    return "\n\n".join(formatted)

def rag_query(query:str,k:int = 3) -> str:
    """
    RAG文本数据查询入口函数
    Args:
        query:用户查询
    Returns:
        检索到的文本内容，如果无结果则返回提示
    """
    try:
        docs = retrieve_data(query,k)
        if not docs:
            return "未找到相关数据"
        return format_docs(docs)
    except Exception as e:
        logger.error(f"相关数据查询失败:{e}")
        return f"数据检索时发生错误:{str(e)}"

def clear_vector_store():
    """清理旧的向量数据库（删除持久化文件夹）"""
    if CHROMA_PERSIST_DIR.exists():
        shutil.rmtree(CHROMA_PERSIST_DIR)
        logger.info(f"✅ 旧向量数据库已成功清理：{CHROMA_PERSIST_DIR}")
    else:
        logger.info(f"ℹ️ 未找到旧的向量数据库文件夹，无需清理。")

if __name__ == "__main__":
    test_query = "什么是高血压？"
    clear_vector_store()
    print(f"测试查询:{test_query}")
    result = rag_query(test_query)
    print(f"检索结果:\n{result}")


# def get_vector_store() -> Chroma:
#     """惰性获取向量库实例，不再在这里加载文档！"""
#     global _vector_store
#     if _vector_store is not None:
#         return _vector_store
#     logger.info("正在初始化文本向量存储(Chroma)...")
#     embeddings_model = get_embedding_model()
#     # 只连接库，不自动导入文档
#     _vector_store = Chroma(
#         persist_directory=str(CHROMA_PERSIST_DIR),
#         embedding_function=embeddings_model,
#         collection_name=COLLECTION_NAME
#     )
#     logger.info("向量存储连接完成")
#     return _vector_store


# # 单独函数：上传用户文件时调用，带上user_id
# def add_user_docs(docs, user_id: str):
#     vs = get_vector_store()
#     metadatas = [{"scope":"user", "user_id": user_id} for _ in docs]
#     vs.add_documents(documents=docs, metadatas=metadatas)

# # 单独函数：导入系统公共文档，只跑一次
# def add_system_docs(docs):
#     vs = get_vector_store()
#     metadatas = [{"scope":"system"} for _ in docs]
#     vs.add_documents(documents=docs, metadatas=metadatas)


# # 检索函数（关键，带过滤实现隔离）
# def user_search(query: str, user_id: str, top_k=3):
#     vs = get_vector_store()
#     # 公共文档 + 当前用户私有文档
#     res = vs.similarity_search(
#         query,
#         k=top_k,
#         where={
#             "$or": [
#                 {"scope": "system"},
#                 {"scope": "user", "user_id": user_id}
#             ]
#         }
#     )
#     return res
