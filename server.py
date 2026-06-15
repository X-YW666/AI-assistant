from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import rich
import uuid
import json
import time
import os

# 导入项目内部模块
from test import t_config
from asray_core import create_graph
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sse_starlette.sse import EventSourceResponse
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# ========= 全局基础路径（适配你的Windows项目，无需修改） =========
base_dir = os.getenv("ASRAY_BASE_DIR", "D:\\python\\my-code-agent")
SQLITE_DB_FILE = os.path.join(base_dir, "graph_memory.db")

# 初始化FastAPI应用
app = FastAPI()

# 全局跨域配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def call_graph(graph, msg, tid="1", init_state=None):
    chat_id = f"chatcmpl-{uuid.uuid4()}"
    created_time = int(time.time())
    config = {"configurable": {"thread_id": tid}, "recursion_limit": 50}

    async def stream_out():
        async with AsyncSqliteSaver.from_conn_string(f"sqlite:///{SQLITE_DB_FILE}") as memory:
            await memory.setup()
            graph_compiled = graph.compile(checkpointer=memory)

            snapshot = await graph_compiled.aget_state(config)
            if snapshot.values:
                state = snapshot.values
            else:
                state = {"messages": [], "extra": {"thread_id": tid}}

            if init_state:
                init_msgs = init_state.get("messages") or init_state.get("message")
                if init_msgs:
                    for m in init_msgs:
                        m_type = m.get("type", "human")
                        content = m.get("content", "")
                        if "path" in m:
                            p_path = os.path.join(base_dir, "prompts", m["path"])
                            if os.path.exists(p_path):
                                with open(p_path, "r", encoding="utf-8") as f:
                                    content = f.read()
                        if m_type == "system":
                            state["messages"].append(SystemMessage(content=content))
                        elif m_type == "human":
                            state["messages"].append(HumanMessage(content=content))
                        elif m_type == "ai":
                            state["messages"].append(AIMessage(content=content))
                if "extra" in init_state:
                    state["extra"].update(init_state["extra"])

            state["messages"].append(msg)

            async for event in graph_compiled.astream_events(state, config, version="v2"):
                data = event.get("data")
                chunk = data.get("chunk") if data else None

                if event.get("event") == "on_chat_model_stream":
                    if chunk and hasattr(chunk, "content"):
                        text = chunk.content
                        r_text = chunk.additional_kwargs.get("reasoning_content", "")
                        delta = {}
                        if text:
                            delta["content"] = text
                        if r_text:
                            delta["reasoning_content"] = r_text

                        if delta:
                            ret = {
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created_time,
                                "model": "asraychat",
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}]
                            }
                            yield json.dumps(ret)

                if event.get("event") == "on_custom_event":
                    if chunk and chunk.get("content"):
                        text = chunk["content"]
                        if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
                            text = text.strip('"')
                        ret = {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created_time,
                            "model": "asraychat",
                            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]
                        }
                        yield json.dumps(ret)

            yield json.dumps({
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created_time,
                "model": "asraychat",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            })
            yield "[DONE]"

    return EventSourceResponse(stream_out())


# 文件解析工具（修复语法错误）
def process_file(ufs, msg: HumanMessage):
    from base_tools import _read_office_logic
    TEXT_EXTENSIONS = {
        '.txt', '.py', '.cpp', '.c', '.h', '.js', '.ts',
        '.md', '.json', '.yaml', '.yml', '.xml', '.html',
        '.css', '.sh', '.log', '.csv', '.ini', '.cfg', '.toml'
    }
    if not isinstance(ufs, list):
        ufs = [ufs]

    for uf in ufs:
        str_path = os.path.join(base_dir, "upload_file", uf)
        if not os.path.exists(str_path):
            continue
        fs = os.listdir(str_path)
        for f in fs:
            full_path = os.path.join(str_path, f)
            ret = _read_office_logic(full_path)
            if ret is not None:
                msg.content.extend(ret)
            else:
                ext = os.path.splitext(f)[1].lower()
                if ext in TEXT_EXTENSIONS:
                    try:
                        with open(full_path, 'r', encoding='utf-8', errors='ignore') as file:
                            content = file.read()
                        msg.content.append({"type": "text", "text": content})
                    except Exception as e:
                        # 修复f-string语法错误
                        msg.content.append({"type": "text", "text": f"读取文件失败: {str(e)}"})


# 主接口逻辑（修复变量名错误）
async def graph_chat(body: dict):
    from base_tools import read_graph
    graph_conf = read_graph(body.get("graph_config", ""))
    if graph_conf is None:
        graph_conf = t_config

    init_state = graph_conf.get("init_state")
    # 修复参数名错误，原代码写成了 graph = await create_graph(graph)
    workflow = await create_graph(graph_conf)

    msg = HumanMessage(
        content=[
            {"type": "text", "text": body.get("messages")[-1]["content"]},
        ])

    if body.get("upload_file") is not None:
        process_file(body.get("upload_file"), msg)

    return await call_graph(workflow, msg, body.get("conversation_id"), init_state)


# 对话接口
@app.post("/v1/chat/completions")
async def chat_completions(body: dict, request: Request):
    rich.print(body)
    return await graph_chat(body)


# 获取会话历史（无独立数据表，直接返回空）
@app.post("/agent/get_user_graph_history")
async def get_user_graph_history(body: dict):
    return {"code": 200, "data": []}


# 根据会话ID读取历史消息（从SQLite读取）
@app.post("/agent/get_garph_history_by_cid")
async def get_graph_history_by_cid(body: dict):
    cid = body.get("cid")
    async with AsyncSqliteSaver.from_conn_string(f"sqlite:///{SQLITE_DB_FILE}") as memory:
        config = {"configurable": {"thread_id": cid}}
        gc = await memory.aget(config)
        if gc is None:
            return {"code": 200, "data": []}
        ml = gc.get("channel_values", {})
        return {"code": 200, "data": ml.get("messages", [])}


# 删除会话记录（SQLite清理）
@app.post("/agent/delete_garph_history_by_cid")
async def delete_graph_history(body: dict):
    cid = body.get("cid")
    async with AsyncSqliteSaver.from_conn_string(f"sqlite:///{SQLITE_DB_FILE}") as memory:
        await memory.setup()
        await memory.adelete_thread(cid)
    return {"code": 200, "data": "success"}


# 列出所有模型
@app.post("/agent/list_llm")
async def list_llm():
    from asray_core import load_models_config
    config = load_models_config()
    models = [{"name": k, "value": k} for k in config.keys()]
    return {"code": 200, "data": models}


# 列出MCP工具
@app.post("/agent/list_mcp")
async def list_mcp():
    from base_tools import mcp_arg_map
    mcps = [{"name": k, "value": k} for k in mcp_arg_map.keys()]
    return {"code": 200, "data": mcps}


# 列出所有Agent配置
@app.post("/agent/list_graph")
async def list_graph():
    ret = [{"Asray": "智能agent"}]
    graphs_dir = os.path.join(base_dir, "graphs")
    if os.path.exists(graphs_dir):
        for f in sorted(os.listdir(graphs_dir)):
            if f.endswith(".json"):
                name = f[:-5]
                desc = ""
                try:
                    with open(os.path.join(graphs_dir, f), 'r', encoding="utf-8") as fp:
                        data = json.load(fp)
                        desc = data.get("description", "")
                except Exception:
                    pass
                ret.append({"name": name, "description": desc})
    return {"code": 200, "data": ret}


# 服务入口
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8899)