# 🏥 医疗健康智能问答系统

基于大语言模型（Qwen / DeepSeek）与检索增强生成（RAG）技术打造的医疗健康智能问答助手。系统采用前后端分离架构，融合了**双层意图识别**、**双轨医学知识库**、**联网搜索**与**多轮对话记忆**，面向大众用户及患者家属提供疾病知识科普、症状分析与就医建议、用药指导、检查报告解读和健康内容总结服务。

> ⚠️ **免责声明**：本系统输出内容仅供健康科普参考，不能替代专业医生的诊断、处方和治疗建议；出现胸痛、呼吸困难、意识障碍、大出血等危急症状时，请立即拨打 120 或前往急诊就医。

## ✨ 核心特性

- 🧠 **双层意图识别引擎**：采用“规则引擎（正则匹配）优先 + LLM 兜底”机制，规则命中时可毫秒级完成意图判断，复杂表述交由 LLM 分类，支持 RAG / 联网搜索 / 闲聊三类工具路由；内置疾病知识答疑、症状分析与用药指导、健康内容总结、实时医疗资讯、日常闲聊五类业务意图。
- 📚 **双轨医学 RAG 知识库**：公共医学知识库（`medical_docs`）与用户专属私有知识库（`user_medical_docs`）隔离设计，支持 docx/txt/xlsx 多格式解析，特别是 Excel 智能按行重组为自然语言；用户可上传病历、检查报告等文件构建个人知识库。
- 🩺 **医疗安全边界**：系统提示词内置结构化回答模板与免责声明，对胸痛、呼吸困难、意识障碍等危急症状优先给出立即就医提醒，降低医疗问答风险。
- 🌐 **实时联网搜索**：集成 Tavily 搜索 API，针对最新医疗资讯、疫情、新药、挂号等时效性问题自动触发网络检索。
- 💾 **多轮会话记忆**：基于 LangGraph + SQLite 持久化检查点，支持多用户并发下的会话隔离与历史上下文回溯。
- 🔒 **完整鉴权体系**：基于 OAuth2 + JWT 实现用户登录认证，保护接口安全。
- 🎨 **轻量级 Web 交互**：FastAPI 提供高并发后端接口，Gradio 构建极速前端交互，支持聊天框直接上传文件。

## 🛠️ 技术栈

- **后端框架**：FastAPI, Uvicorn
- **AI 框架**：LangChain, LangGraph, LangChain-OpenAI, LangChain-Community
- **向量数据库**：ChromaDB
- **大语言模型**：通义千问（DashScope OpenAI 兼容接口），可选 DeepSeek
- **前端界面**：Gradio
- **数据存储**：SQLite, Pandas
- **其他**：PyJWT, Passlib, Tavily, Python-Dotenv

## 🚀 快速开始

### 1. 环境准备

建议使用 Python 3.10 及以上版本，并创建虚拟环境：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. 安装依赖

在项目根目录执行（依赖版本以本机验证通过的为准）：

```bash
pip install fastapi uvicorn langchain langchain-openai langchain-community langchain-chroma langchain-text-splitters langgraph chromadb gradio python-dotenv pyjwt passlib python-multipart pandas openpyxl python-docx tavily-python concurrent-log-handler dashscope requests
```

### 3. 配置环境变量

在项目根目录下创建 `.env` 文件，填入你的 API 密钥与签名密钥：

```dotenv
# 通义千问 / DashScope（默认使用）
DASHSCOPE_API_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_API_KEY=sk-你的DashScope密钥

# DeepSeek（可选；将 utils/config.py 中的 LLM_TYPE 改为 deepseek 时使用）
DEEPSEEK_API_BASE=https://api.deepseek.com/v1
DEEPSEEK_API_KEY=sk-你的DeepSeek密钥

# Tavily 联网搜索
TAVILY_API_KEY=tvly-你的Tavily密钥

# JWT 签名密钥（生产环境请替换为足够强度的随机值）
SECRET_KEY=your-secret-key
```

### 4. 准备医学知识库数据

在项目根目录的 `data/` 文件夹中放入医学相关文档（支持 `.txt`、`.docx`、`.xlsx`，如疾病科普、诊疗规范、用药说明、健康宣教材料等）。仓库自带 `data/medical_knowledge.txt` 作为示例医学知识库。

系统采用**惰性初始化**：首次进行知识库检索时才会自动解析并构建向量库。如需手动重建，可执行：

```bash
python utils/rag.py
```

该命令会先清空 `utils/chroma_docs/`，再重新向量化 `data/` 下的医学文档。

> 说明：原模板中的法律、翻译练习、员工信息等非医疗数据已归档至 `legacy_data/`，不会参与检索；确认不再需要时可直接删除该目录。

### 5. 启动服务

**启动后端 API 服务**：

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

**启动前端 Gradio 界面**（另开一个终端）：

```bash
python front_end.py
```

启动成功后，访问 Gradio 默认地址（通常为 `http://localhost:7860`）即可体验。

默认测试账号：账号 `123`，密码 `123456`。

## 📌 补充说明

- 切换模型：修改 `utils/config.py` 中的 `LLM_TYPE`（默认 `qwen`，可选 `deepseek`），并确保对应环境变量已配置。
- 用户上传的文件保存在 `user_data/uploads/`，并向量化到 `user_data/chroma_user/`，仅用于构建当前用户的私有知识库。
- 医疗问答结果仅供参考，请以专业医生的诊断和治疗建议为准。
