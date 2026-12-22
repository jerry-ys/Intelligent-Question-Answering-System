'''
# 通用完整流程
1. **登录流程**
前端提交账号密码 → `/token` → `authenticate_user` 校验 → 签发 JWT 返回给前端保存。
2. **鉴权规则（所有其他接口）**
请求头携带 `Authorization: Bearer xxx`，`Depends(get_current_user)`：校验 JWT 签名 + 过期，解析身份，确认用户存在；校验失败直接 401。
3. **会话流程**
   - `/sessions`：读取 SQLite 的 LangGraph checkpoint 表，列出该用户全部会话；
   - `/history/{thread_id}`：读取指定会话消息记录，返回对话历史；
   - `/chat`：传入问题 + thread_id，交给 Agent 跑对话，自动持久化会话状态；没有 thread_id 自动新建会话。
4. **私有 RAG 流程**`/upload`：上传文件，本地保存 + 解析向量化入库；后续 `/chat` 打开 `use_user_rag=True` 时，大模型可以检索该用户自己上传的文档做回答。
这是面向医疗健康场景的问答后端，实现：账号登录 + JWT 鉴权、多用户会话隔离持久化、文件上传私有知识库、RAG 增强问答、对话历史管理。
'''


import os
import uuid #用于生成唯一id
import sqlite3
from fastapi import FastAPI,Depends,HTTPException,UploadFile,File #核心，依赖，异常，文件上传
from fastapi.middleware.cors import CORSMiddleware #跨域，允许前端浏览器访问
from pydantic import BaseModel #数据模型
from datetime import timedelta #时间

from auth import (
    authenticate_user,create_access_token,get_current_user,
    fake_users_db,ACCESS_TOKEN_EXPIRE_MINUTES,OAuth2PasswordRequestForm
)
from agent import run_conversation_api
from utils.config import Config
from utils.memory_sqlite import get_sqlite_saver
from utils.user_rag import add_user_documents

app = FastAPI(title = "医疗健康智能问答API",version = "1.0")
app.add_middleware(
    CORSMiddleware, #跨域，浏览器有同源策略，不允许跨域请求
    allow_origins = ["*"], #允许任何网站都可以调用这个接口
    allow_credentials = True, #允许携带cookie
    allow_methods = ["*"], #允许任何请求方法，GET、POST、PUT、DELETE、PATCH 等全部放行。
    allow_headers = ["*"] #允许任何请求头
)
#请求体模型 `/chat` 使用
class Question(BaseModel):
    question:str 
    thread_id:str = None
    user_id:str = None
    use_user_rag:bool = False

class QuestionResponse(BaseModel):
    answer:str
    thread_id:str
    user_id:str

@app.post("/token",summary = "用户获取登录令牌")
async def login(form_data:OAuth2PasswordRequestForm = Depends()):
    user = authenticate_user(fake_users_db,form_data.username,form_data.password)
    if not user:
        raise HTTPException(
            status_code = 401,
            detail = "账号或密码错误",
            headers = {"WWW-Authenticate":"Bearer"}
        )
    access_token_expires = timedelta(minutes = ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data = {"sub":user["phone"],"user_id":user["user_id"]},
        expires_delta = access_token_expires
    )
    return {
        "access_token":access_token,
        "token_type":"bearer",
        "user_id":user["user_id"],
        "nickname":user["nickname"]
    }

@app.get("/sessions",summary = "获取所有用户会话")
async def get_sessions(current_user:dict = Depends(get_current_user)):
    user_id = current_user["user_id"]
    db_path = Config.MEMORY_DB_PATH

    try:
        conn = sqlite3.connect(db_path,check_same_thread = False)
        cursor = conn.cursor() #游标用来发送 SQL、拿查询结果
        cursor.execute(
            '''
            SELECT DISTINCT thread_id,created_at 
            FROM checkpoints
            WHERE thread_id LIKE ?
            ORDER BY created_at DESC
            ''',
            (f"{user_id}___%",)
            )
        # - `SELECT DISTINCT thread_id,created_at`：选出不重复的 `thread_id` 和 `created_at`；`DISTINCT` 去重，避免同一个会话多次出现
        # - `FROM checkpoints`：从 `checkpoints` 表（LangGraph 存会话快照的表）查询
        # - `WHERE thread_id LIKE ?`：条件匹配，`?` 是参数占位符，防止 SQL 注入
        # - `(f"{user_id}__%",)`：传给 `?` 的值。`%` 是 SQL 通配符，代表任意后续字符；意思是：**thread_id 以 `user_id__` 开头的记录**，用来隔离不同用户的会话
        # - `ORDER BY created_at DESC`：按创建时间倒序，最新的会话排在前面
        sessions = []
        for row in cursor.fetchall():
            full_thread_id = row[0]
            create_time = row[1]
            real_thread_id = full_thread_id.split("___")[-1]
            sessions.append({
                "session_id":real_thread_id,
                "session_name":f"会话{real_thread_id[-4:]}",
                "update_time":create_time
            })

        conn.close()
        return {"sessions":sessions}

    except Exception as e:
        raise HTTPException(status_code = 500,detail = f"获取会话失败:{str(e)}")
# ------------------------------
# 3. 获取指定会话的历史消息（从LangGraph内存取）
# ------------------------------
@app.get("/history/{thread_id}",summary = "获取指定会话历史")
async def get_history(
    thread_id:str,
    current_user:dict = Depends(get_current_user)
):
    user_id = current_user["user_id"]
    langgraph_thread_id = f"{user_id}___{thread_id}"

    try:
        saver = get_sqlite_saver()
        checkpoint = saver.get(
            {"configurable":{"thread_id":langgraph_thread_id}}
        )## 获取指定会话的历史消息，内部自动反序列化成Python字典
        history = []
        if checkpoint and "channel_values" in checkpoint:
            messages = checkpoint["channel_values"].get("messages",[])
            for msg in messages:
                role = msg["role"]
                content = msg["content"]

                if role == "user":
                    history.append({"question":content,"answer":None,"time":""})
                elif role == "assistant":
                    history.append({"question":None,"answer":content,"time":""})

        return {"history":history}

    except Exception as e:
        raise HTTPException(status_code = 500,detail = f"获取历史失败:{str(e)}")

@app.post("/upload",summary = "上传病历/检查报告等医学资料并解析入库")
async def upload_files(
    files:list[UploadFile] = File(...),
    current_user:dict = Depends(get_current_user)
):
    saved_paths = []
    try:
        for file in files:
            ## 构造保存路径：data/user_uploads/用户ID_文件名
            user_id = current_user["user_id"]
            save_path = os.path.join(Config.USER_UPLOAD_DIR,f"{user_id}_{file.filename}")

            with open(save_path,"wb") as f:
                content = await file.read()
                f.write(content)
            saved_paths.append(save_path)

        add_user_documents(saved_paths)
        return {"status":"success","message":f"成功解析并上传{len(files)}个文件"}
    except Exception as e:
        raise HTTPException(status_code = 500,detail = f"文件上传处理失败:{str(e)}")

@app.post("/chat",response_model = QuestionResponse,summary = "智能问答接口")
async def chat(req:Question,current_user:dict = Depends(get_current_user)):
    thread_id = req.thread_id or str(uuid.uuid4())
    user_id = current_user["user_id"]
    try:
        answer = run_conversation_api(
            question = req.question,
            thread_id = thread_id,
            user_id = user_id,
            use_user_rag = req.use_user_rag
        )
        return {"answer":answer,"thread_id":thread_id,"user_id":user_id}
    except Exception as e:
        raise HTTPException(status_code = 500,detail = f"服务异常:{str(e)}")