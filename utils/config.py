import os

class Config:
    LOG_FILE = "logfile/app.log" #日志文件路径
    if not os.path.exists(os.path.dirname(LOG_FILE)):
        os.makedirs(os.path.dirname(LOG_FILE))
    MAX_BYTES = 5*1024*1024 #日志文件最大字节数
    BACKUP_COUNT = 3 #日志文件备份数量
    LLM_TYPE = "qwen" #LLM类型
    MEMORY_DB_PATH = "memory/memory_db" #内存数据库路径（短期记忆/会话上下文信息）
    # SQL_AGENT_DB_PATH = "data/app.db" #SQL代理数据库路径
    USER_UPLOAD_DIR = "user_data/uploads" #用户上传的文件目录
    USER_CHROMA_DIR = "user_data/chroma_user" #用户文件向量化后的目录
    for d in [USER_UPLOAD_DIR,USER_CHROMA_DIR]:
        if not os.path.exists(d):
            os.makedirs(d,exist_ok = True)