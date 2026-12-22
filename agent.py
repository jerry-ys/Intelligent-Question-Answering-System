from 重现.utils.models import ResponseFormat


import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

from utils.memory_sqlite import get_sqlite_saver
from utils.logger import LoggerManager
from utils.config import Config
from utils.models import Context,ResponseFormat
from utils.llms import get_llm
from utils.intent import get_intent
from utils.rag import rag_query
from utils.user_rag import user_rag_query
from utils.tavily_search import tavily_search

load_dotenv()
logger = LoggerManager.get_logger()
llm_chat,llm_embedding = get_llm(Config.LLM_TYPE)
SYSTEM_PROMPT = f"""
你是「医疗健康智能问答助手」，面向大众用户及患者家属，核心能力包括：疾病知识科普、症状分析与就医建议、用药指导、检查报告解读、健康内容总结提炼。

---
### 核心回答规范
1.  **回答策略**：请优先基于用户提供的「参考资料」进行回答。如果参考资料信息不足，**你可以结合自身的通用医学知识进行补充和解答**，但需要在回答中说明哪些是基于资料的，哪些是基于通用知识的。
2.  语言专业易懂，条理清晰，避免无关内容。
3.  不同场景回答格式要求：
    - 【疾病知识答疑】：
        1.  核心定义：xxx
        2.  关键要点：
            - 要点1
            - 要点2
        3.  易混淆点：xxx
    - 【症状分析与用药指导】：
        1.  可能原因：
            - 原因1：xxx
            - 原因2：xxx
        2.  处理与用药建议：xxx
        3.  就医提醒：xxx
    - 【健康内容总结】：
        1.  核心要点：
            - 要点1
            - 要点2
        2.  重点注意事项：
            - 重点：xxx
            - 注意：xxx

4.  边界处理：
    - 仅当「参考资料」完全为空，且该问题属于极度冷门的专业医学问题时，再告知用户：“当前参考资料中未包含相关内容，请补充更多健康信息或上传检查报告后再提问。”
    - 涉及胸痛、呼吸困难、意识障碍、大出血等危急症状时，须首先提醒用户立即拨打120或前往急诊就医。
    - 回答仅供参考，不能替代专业医生的诊断和治疗建议，具体用药请遵医嘱或药品说明书。
    - 不回答与医疗健康无关的问题。

---
请结合用户提供的「参考资料」和问题，生成符合上述规范的回答。
"""
checkpointer = get_sqlite_saver()

agent = create_agent(
    model = llm_chat,
    system_prompt = SYSTEM_PROMPT,
    context_schema = Context,
    response_format = ToolStrategy[ResponseFormat](ResponseFormat),
    checkpointer = checkpointer
)

def run_conversation_api(
        question:str,
        thread_id:str = "1",
        user_id:str = "1",
        use_user_rag:bool = False
        ):
    """
    正确版本：意图识别 → 调用工具 → 拼装prompt → 生成回答
    """
    intent_info = get_intent(question)
    intent = intent_info["intent"]
    need_tool = intent_info["need_tool"]
    tool_type = intent_info["tool_type"]
    context = ""
    if need_tool:
        if tool_type == "web_search":
            context = tavily_search(question)
        elif tool_type == "rag":
            if use_user_rag:
                logger.info("🔍 触发用户上传文件 RAG 检索")
                if intent == "disease_knowledge":
                    context = user_rag_query(question, 3)
                elif intent == "symptom_analysis":
                    context = user_rag_query(question, 5)
                elif intent == "content_summary":
                    context = user_rag_query(question, 8)
                else:
                    context = user_rag_query(question, 3)
            else:
                # 走系统内置知识库检索
                if intent == "disease_knowledge":
                    context = rag_query(question, 3)
                elif intent == "symptom_analysis":
                    context = rag_query(question, 5)
                elif intent == "content_summary":
                    context = rag_query(question, 8)
    content = f"参考资料：{context}\n用户问题：{question}"
    print(f"🔍 最终传给大模型的参考资料长度: {len(context)}")
    if len(context) < 10 and need_tool:
        print("⚠️ 警报：参考资料几乎为空！请检查 RAG 检索结果。")
    langgraph_thread_id = f"{user_id}__{thread_id}"
    config = {
        "configurable":{
            "thread_id":langgraph_thread_id
        }
    }
    response = agent.invoke(
        {"message":[{"role":"user","content":content}]},
        config = config,
        context = Context(user_id = user_id)
    )
    structured = response.get("structured_response")
    if structured:
        answer = structured.answer
    else:
        answer = response["messages"][-1].content
    return answer

if __name__ == "__main__":
    question = "你好"
    answer = run_conversation_api(question)
    print(answer)