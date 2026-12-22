import re
import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from utils.llms import get_llm

class RuleIntentRecognizer:
    def __init__(self):
        self.rules = {
            "disease_knowledge": [
                "是什么", "定义", "概念", "解释", "原理", "含义",
                "特点", "作用", "怎么理解", "介绍一下", "详解",
                "病因", "原因", "症状", "表现", "危害", "并发症",
                "传染", "遗传", "预防", "什么是",
                "疾病", "病情", "疫苗", "体检", "慢性病", "感冒"
            ],
            "symptom_analysis": [
                "怎么办", "怎么治", "如何治疗", "吃什么药", "用什么药",
                "用药", "剂量", "副作用", "能吃吗", "可以一起",
                "检查", "报告", "指标", "偏高", "偏低", "正常值",
                "诊断", "治疗", "缓解", "护理", "注意事项", "过敏",
                "疼", "痛", "发热", "发烧", "咳嗽", "腹泻", "呕吐", "皮疹", "乏力"
            ],
            "health_summary": [
                "总结", "重点", "归纳", "梳理", "概括",
                "提炼", "主要内容", "全文总结", "梳理要点",
                "精简", "汇总", "梗概", "核心内容", "回顾",
                "医嘱", "饮食注意", "健康建议"
            ],
            "general_chat": [
                "你好", "在吗", "哈喽", "嗨", "谢谢", "再见", "拜拜",
                "你是谁", "能做什么", "有什么功能", "你能干什么",
                "聊聊天", "有空吗", "早上好", "下午好", "晚上好"
            ],
            "web_search": [
                "最新", "现在", "目前", "实时", "新闻", "资讯",
                "查一下", "搜索", "网上", "网络上", "今年", "今年最新",
                "疫情", "新药", "医院", "挂号", "专家", "现状", "外网资料"
            ]
        }

    def recognize(self,question):
        q = question.strip().lower()
        score = {
            "disease_knowledge":0,
            "symptom_analysis":0,
            "health_summary":0,
            "general_chat":0,
            "web_search":0
        }
        for intent,keywords in self.rules.items():
            for kw in keywords:
                if re.search(kw,q):
                    score[intent] += 1

        best_intent = max(score,key = score.get)
        best_score = score[best_intent]
        confidence = min(best_score/2,1.0)

        if best_score == 0:
            return{
                "intent":"general_chat",
                "confidence":0.0,
                "need_tool":False,
                "tool_type":"none"
            }
        if best_intent == "general_chat":
            need_tool = False
            tool_type = "none"
        elif best_intent == "web_search":
            need_tool = True
            tool_type = "web_search"
        else:
            need_tool = True
            tool_type = "rag"
        return {
            "intent":best_intent,
            "confidence":confidence,
            "need_tool":need_tool,
            "tool_type":tool_type
        }

rule_recognizer = RuleIntentRecognizer()
llm,_ = get_llm()
prompt = ChatPromptTemplate.from_template("""
你是医疗问答助手的决策引擎，仅输出标准JSON，禁止额外回答、解释。

规则说明：
1. 工具选择规则
- 询问已上传文件、疾病健康知识、症状分析、用药指导、健康内容总结 → 选用工具：rag
- 询问实时信息、最新医疗资讯、医院挂号、外部常识、网络资讯 → 选用工具：web_search
- 日常打招呼、闲聊、问候 → 不使用工具：none

2. 业务意图分类（四选一）
disease_knowledge：疾病健康知识答疑
symptom_analysis：症状分析与用药指导
health_summary：健康内容总结
general_chat：日常闲聊

输出字段要求：
- need_tool：布尔值，true=需要工具，false=不需要
- tool_type：字符串，可选值：rag / web_search / none
- intent：字符串，上面四类意图名称
- confidence：0~1之间小数

严格按格式输出JSON。
用户问题：{question}
""")

chain = prompt | llm | StrOutputParser()

def llm_intent(question):
    try:
        res = chain.invoke({"question":question})
        res = res.replace("```json", "").replace("```", "").strip()
        data = json.loads(res)
        data.setdefault("need_tool",False)
        data.setdefault("tool_type","none")
        data.setdefault("intent","general_chat")
        data.setdefault("confidence",0.5)
        return data
    except:
        return {
            "need_tool":False,
            "tool_type":"none",
            "intent":"general_chat",
            "confidence":0.5
        }

THRESHOLD = 0.6

def get_intent(question):
    rule_result = rule_recognizer.recognize(question)
    if rule_result["confidence"] >= THRESHOLD:
        return rule_result
    return llm_intent(question)