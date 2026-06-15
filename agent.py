import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from typing import Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

# 导入工具列表
from tools import tools

# 加载 .env 环境变量
load_dotenv()


# 1. 定义Agent全局状态，用来存储对话历史
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


# 2. 初始化大模型，对接CC Switch本地代理
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    base_url=os.getenv("CC_SWITCH_BASE_URL"),
    api_key=os.getenv("CC_SWITCH_API_KEY"),
    temperature=0.3,
)

# 给模型绑定工具，让模型知道可以调用哪些能力
llm_with_tools = llm.bind_tools(tools)


# 3. 定义对话节点：调用大模型生成回复/工具调用指令
def chatbot_node(state: AgentState):
    # 读取对话历史
    messages = list(state["messages"])

    # 在对话最前面加入系统设定，规范Agent行为
    system_prompt = """你是一个专业的本地代码助手，对标Claude Code。
你可以调用工具查看本地文件、执行终端命令、编写代码。
回答简洁专业，优先给出可直接运行的代码。
执行操作前先确认安全性，禁止执行危险命令。"""
    messages.insert(0, SystemMessage(content=system_prompt))

    # 调用大模型
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# 4. 构建LangGraph执行流程图
def build_agent():
    builder = StateGraph(AgentState)

    # 添加两个节点：对话模型、工具执行
    builder.add_node("chatbot", chatbot_node)
    builder.add_node("tools", ToolNode(tools))

    # 设置入口：从对话节点开始
    builder.set_entry_point("chatbot")

    # 添加条件边：模型回复后，自动判断是否需要调用工具
    builder.add_conditional_edges("chatbot", tools_condition)

    # 工具执行完成后，回到对话节点继续处理结果
    builder.add_edge("tools", "chatbot")

    # 编译图，生成可运行的Agent实例
    return builder.compile()


# 导出全局可用的Agent
agent = build_agent()