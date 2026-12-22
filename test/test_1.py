import os
from utils.llms import get_llm

qwen,_ = get_llm()
response = qwen.invoke("请简述高血压的诊断标准。")
print(response.content)