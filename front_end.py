import gradio as gr
import uuid
import requests #用来发HTTP请求调用后端API
import os

BASE_URL = "http://localhost:8000"

# `requests.post(...)` 返回一个 `requests.Response` 对象（变量名叫 `resp`），它包含整套 HTTP 结果：
# - `resp.status_code`：HTTP 状态码（200 / 401 / 500 等）
# - `resp.text`：原始响应文本字符串
# - `resp.json()`：把返回的 JSON 文本解析成 Python 字典（只有后端返回合法 json 才可以正常调用）
# - `resp.headers`：响应头

def login(username,password):
    try:
        resp = requests.post(
            f"{BASE_URL}/token",
            data = {"username":username,"password":password}
        )
        if resp.status_code == 200:
            data = resp.json()
            token = data["access_token"]
            user_id = data["user_id"]
            return gr.update(visible = True),f"✅ 登录成功 | 用户ID：{user_id}", token, user_id
        else:
            gr.Warning("账号或密码错误")
            return gr.update(visible = True),"登录失败","",""
    except requests.exceptions.Timeout:
        gr.Error("请求超时！后端响应过慢")
        return gr.update(visible = True),"超时","",""
    except requests.exceptions.ConnectionError:
        gr.Error("无法连接后端，请确认uvicorn(api.py)已经启动")
        return gr.update(visible = True),"连接失败","",""
    except Exception as e:
        gr.Error(f"登录异常：{str(e)}")
        return gr.update(visible = True),f"异常:{str(e)}","",""

def new_session(all_sessions,cur_session,token,user_id):
    new_id = str(uuid.uuid4())[:6]
    all_sessions[new_id] = []
    return all_sessions,new_id,gr.update(choices = list(all_sessions.keys()),value = new_id),[]

def switch_session(session_id,all_sessions):
    return all_sessions.get(session_id,[])

def send_message(data,cur_session,all_sessions,token,user_id):
    if not token:
        gr.Warning("请先登录!")
        return {},all_sessions.get(cur_session,[]),all_sessions

    text = data.get("text","")
    files = data.get("files",[])

    if not text and not files:
        return {},all_sessions.get(cur_session,[]),all_sessions

    use_user_rag = False

    if files:
        try:
            headers = {"Authorization":f"Bearer {token}"}
            upload_files = [("files",(os.path.basename(f),open(f,"rb"))) for f in files]
            resp = requests.post(f"{BASE_URL}/upload",files = upload_files,headers = headers)

            for _,file_tuple in upload_files:
                file_tuple[1].close()

            if resp.status_code == 200:
                use_user_rag = True
                gr.Info("文件上传并解析成功！")
            else:
                gr.Warning("文件上传失败，将使用内置医学知识库回答")
        except Exception as e:
            gr.Warning(f"文件上传异常:{str(e)}")

    try:
        headers = {"Authorization":f"Bearer{token}"}
        payload = {
            "question":text,
            "thread_id":cur_session,
            "use_user_rag":use_user_rag
        }
        resp = requests.post(f"{BASE_URL}/chat",json = payload,headers = headers)
        if resp.status_code == 200:
            answer = resp.json()["answer"]
        else:
            answer = f"{resp.json().get('detail','未知错误')}"
    except Exception as e:
        answer = f"后端接口调用失败:{str(e)}"

    all_sessions[cur_session].append((text,answer))
    return {},all_sessions[cur_session],all_sessions

with gr.Blocks(title = "医疗健康智能问答系统") as demo:
    all_sessions = gr.State({})
    cur_session = gr.State(None)
    token_state = gr.State("")
    user_id_state = gr.State("")

    with gr.Row():
        info_text = gr.Textbox(value = "未登录",scale = 8,interactive = False)
        login_btn = gr.Button("登录",scale = 1)

    with gr.Column(visible = False) as login_panel:
        username = gr.Textbox(label = "账号")
        password = gr.Textbox(label = "密码",type = "password")
        submit_login = gr.Button("确认登录")

    with gr.Row():
        with gr.Column(scale = 1):
            new_chat_btn = gr.Button("➕新建对话")
            session_list = gr.Radio(label = "历史对话",choices = [])
        with gr.Column(scale = 3):
            chatbot = gr.Chatbot(height = 500,type = "messages")
            msg_input = gr.MultimodalTextbox(file_types = [".txt",".pdf",".docx"],placeholder = "请描述您的症状或健康问题，也可上传检查报告、病历等文件")

    login_btn.click(lambda:gr.update(visible = True),None,login_panel)
    submit_login.click(
        login,
        inputs = [username,password],
        outputs = [login_panel,info_text,token_state,user_id_state],
    )

    new_chat_btn.click(
        new_session,
        inputs = [all_sessions,cur_session,token_state,user_id_state],
        outputs = [all_sessions,cur_session,session_list,chatbot]
    )

    session_list.change(
        switch_session,
        inputs = [session_list,all_sessions],
        outputs = [chatbot]
    )

    msg_input.submit(
        send_message,
        inputs = [msg_input,cur_session,all_sessions,token_state,user_id_state],
        outputs = [msg_input,chatbot,all_sessions]
    )

if __name__ == "__main__":
    demo.launch()