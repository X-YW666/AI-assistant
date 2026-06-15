import asyncio
import os
import argparse
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from rich.console import Console
from rich.panel import Panel
from rich.live import Live
from rich.text import Text

# ========== 环境变量与路径配置 ==========
os.environ["OPENAI_API_KEY"] = "local-test-key"
os.environ["OPENAI_API_BASE"] = "http://127.0.0.1:15721/v1"
os.environ["OPENAI_API_TYPE"] = "openai"

# 自动获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["ASRAY_BASE_DIR"] = BASE_DIR

# 导入项目核心模块
from asray_core import create_graph, shared_memory

# ========== Agent 核心配置 ==========
t_config = {
    "start": "chatbot",
    "nodes": [
        {
            "name": "chatbot",
            "type": "llm_invoke",
            "conf": {
                "before_invoke": {
                    "system_prompt_hook.SystemPromptHook": {},
                    "multimodal_hook.MultimodalHook": {},
                    "deepseek_reasoning_hook.DeepSeekReasoningHook": {}
                },
                "after_invoke": {
                    "async_result_hook.AsyncResultHook": {}
                }
            }
        },
        {
            "name": "tools",
            "type": "base_tool_call"
        }
    ],
    "edges": {
        "chatbot": [
            {
                "type": "cond",
                "conf": {
                    "type": "msg_find",
                    "conf": {
                        "<tool_call>": {"to": "tools"},
                        "[AsyncAgentResult] call_id": {"to": "chatbot"}
                    }
                }
            }
        ],
        "tools": [
            {"type": "goto", "to": "chatbot"}
        ]
    },
    "llm_config": {
        "model_name": "deepseek-v4-pro",
        "temperature": 0.3,
        "max_tokens": 52000,
        "top_p": 0.9,
        "tools": [
            "bash_windows", "write_file", "replace", "grep_search",
            "read_text_file", "read_doc_file",
            "list_all_agent", "list_all_skill", "load_skill", "call_agents",
            "manager_agent_state", "update_user_memory",
            "rag_save_usermemory", "rag_load_user_memory",
            "browser_tool", "web_fetch"
        ]
    },
    "description": "Asray CLI Agent"
}

# 初始化控制台
console = Console()


async def run_cli(thread_id: str, model_name: str = None, debug: bool = False):
    # 覆盖模型名称
    if model_name:
        t_config["llm_config"]["model_name"] = model_name

    _debug = debug
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 50
    }

    # 构建LangGraph流程图
    try:
        workflow = await create_graph(t_config)
        app = workflow.compile(checkpointer=shared_memory)
    except Exception as e:
        console.print(f"[bold red]创建Agent失败: {str(e)}[/bold red]")
        if _debug:
            import traceback
            console.print(traceback.format_exc())
        return

    # 初始化会话状态
    try:
        snapshot = await app.aget_state(config)
        state = snapshot.values if snapshot.values else {"messages": [], "extra": {"thread_id": thread_id}}
    except Exception as e:
        console.print(f"[yellow]加载状态失败，使用初始状态: {str(e)}[/yellow]")
        state = {"messages": [], "extra": {"thread_id": thread_id}}

    # 欢迎界面
    console.print(Panel.fit(
        "[bold blue]Asray Agent CLI[/bold blue]\n"
        f"[green]Thread ID:[/green] {thread_id}\n"
        f"[green]Model:[/green] {t_config['llm_config']['model_name']}\n"
        f"[green]Debug:[/green] {_debug}\n\n"
        "指令: /exit 退出 | /clear 清屏 | /show_state 查看状态\n"
        "      /debug 切换调试 | /graph 查看结构 | /checkpoint 检查点",
        title="Welcome",
        border_style="blue"
    ))

    # 主交互循环
    while True:
        try:
            user_input = input(">>> ").strip()
            if not user_input:
                continue

            # ========== 指令处理 ==========
            # 退出
            if user_input.lower() in ["/exit", "/quit"]:
                console.print("[yellow]Bye![/yellow]")
                break

            # 清屏
            if user_input.lower() == "/clear":
                os.system("cls")
                continue

            # 查看状态
            if user_input.lower() == "/show_state":
                console.print("\n" + "=" * 20 + " CURRENT STATE " + "=" * 20, style="blue")
                msgs = state.get("messages", [])
                console.print(f"[dim]共 {len(msgs)} 条消息[/dim]\n")
                for idx, msg in enumerate(msgs):
                    if isinstance(msg, ToolMessage):
                        content_preview = str(msg.content)[:300]
                        console.print(f"[{idx}] [bold magenta]🔧 Tool ({msg.name}):[/bold magenta] {content_preview}...")
                        console.print(f"     [dim]tool_call_id: {msg.tool_call_id}[/dim]")
                    elif isinstance(msg, HumanMessage):
                        console.print(f"[{idx}] [bold green]Human:[/bold green] {msg.content}")
                    elif isinstance(msg, AIMessage):
                        console.print(f"[{idx}] [bold cyan]AI:[/bold cyan] {msg.content}")
                        if hasattr(msg, 'tool_calls') and msg.tool_calls:
                            for tc in msg.tool_calls:
                                args_preview = str(tc.get('args', ''))[:100]
                                console.print(f"     [dim]工具调用: {tc.get('name')} {args_preview}[/dim]")
                    elif isinstance(msg, SystemMessage):
                        console.print(f"[{idx}] [bold yellow]System:[/bold yellow] {msg.content[:200]}...")
                    else:
                        console.print(
                            f"[{idx}] [bold white]{type(msg).__name__}:[/bold white] {str(msg.content)[:200]}")

                if state.get("extra"):
                    console.print("\n[bold magenta]Extra Data:[/bold magenta]")
                    safe_extra = {k: v for k, v in state["extra"].items() if not k.startswith("_")}
                    console.print(safe_extra)

                console.print("=" * 55 + "\n", style="blue")
                continue

            # 切换调试模式
            if user_input.lower() == "/debug":
                _debug = not _debug
                console.print(f"[yellow]调试模式: {'开启' if _debug else '关闭'}[/yellow]")
                continue

            # 查看图结构
            if user_input.lower() == "/graph":
                console.print("\n" + "=" * 20 + " GRAPH STRUCTURE " + "=" * 20, style="blue")
                console.print(f"[bold]入口节点:[/bold] {t_config['start']}")
                console.print("\n[bold]节点列表:[/bold]")
                for node in t_config["nodes"]:
                    hooks_count = 0
                    if node.get("conf"):
                        hooks_count += len(node["conf"].get("before_invoke", {}))
                        hooks_count += len(node["conf"].get("after_invoke", {}))
                    extra_info = f" ({hooks_count} 个钩子)" if hooks_count > 0 else ""
                    console.print(f"  • {node['name']} ({node['type']}){extra_info}")

                console.print("\n[bold]边与流转规则:[/bold]")
                for src, edges in t_config["edges"].items():
                    for e in edges:
                        if e["type"] == "goto":
                            console.print(f"  {src} → {e['to']}")
                        elif e["type"] == "cond":
                            rules = e["conf"]["conf"]
                            for condition, target in rules.items():
                                console.print(f"  {src} --[{condition}]--> {target['to']}")

                console.print(f"\n[bold]可用工具:[/bold] {', '.join(t_config['llm_config']['tools'])}")
                console.print("=" * 55 + "\n", style="blue")
                continue

            # 查看检查点
            if user_input.lower() == "/checkpoint":
                try:
                    snapshot = await app.aget_state(config)
                    msg_count = len(snapshot.values.get("messages", [])) if snapshot.values else 0
                    console.print("\n" + "=" * 20 + " CHECKPOINT INFO " + "=" * 20, style="blue")
                    console.print(f"[green]会话ID:[/green] {thread_id}")
                    console.print(f"[green]消息总数:[/green] {msg_count}")
                    console.print(f"[green]下一节点:[/green] {snapshot.next if snapshot.next else '无（对话结束）'}")
                    console.print("=" * 55 + "\n", style="blue")
                except Exception as e:
                    console.print(f"[red]获取检查点失败: {str(e)}[/red]")
                continue

            # ========== 正常对话处理 ==========
            state["messages"].append(HumanMessage(content=user_input))

            console.print("[bold cyan]Agent:[/bold cyan] ", end="")
            reasoning_text = ""
            content_text = ""
            reasoning_started = False
            content_started = False

            # 流式输出
            with Live(Text(""), console=console, refresh_per_second=20, transient=False) as live:
                async for event in app.astream_events(state, config, version="v2"):
                    kind = event["event"]
                    chunk = event.get("data", {}).get("chunk")

                    # 处理LLM流式输出
                    if kind == "on_chat_model_stream" and chunk:
                        r_content = chunk.additional_kwargs.get("reasoning_content", "")
                        if r_content:
                            reasoning_started = True
                            reasoning_text += r_content

                        if chunk.content:
                            content_started = True
                            content_text += chunk.content

                        # 组装显示内容
                        display_parts = []
                        if reasoning_started:
                            if content_started:
                                display_parts.append(("[思考完毕]\n", "dim"))
                            else:
                                display_parts.append((f"[思考中...]\n{reasoning_text}", "dim"))
                        if content_started:
                            display_parts.append((content_text, ""))

                        live.update(Text.assemble(*display_parts))

                    # 处理自定义事件
                    elif kind == "on_custom_event" and event.get("name") == "custom_ret":
                        custom_data = event.get("data", {})
                        txt = custom_data.get("chunk", {}).get("content", "")
                        if txt:
                            content_text += f"\n[工具执行] {txt}\n"
                            live.update(Text(content_text))

            console.print()

            # 更新状态
            try:
                snapshot = await app.aget_state(config)
                if snapshot.values:
                    state = snapshot.values
            except Exception as e:
                if _debug:
                    console.print(f"[dim]更新状态警告: {str(e)}[/dim]")

        except KeyboardInterrupt:
            console.print("\n[dim]输入已取消[/dim]")
            continue
        except EOFError:
            console.print("\n[yellow]程序退出[/yellow]")
            break
        except Exception as e:
            console.print(f"\n[bold red]运行错误: {str(e)}[/bold red]")
            if _debug:
                import traceback
                console.print("\n[bold yellow]--- 详细错误栈 ---[/bold yellow]")
                console.print(traceback.format_exc())


def main():
    parser = argparse.ArgumentParser(description="Asray Agent CLI")
    parser.add_argument("--thread-id", type=str, default="session_001", help="会话线程ID")
    parser.add_argument("--model", type=str, help="指定使用的模型名称")
    parser.add_argument("--debug", action="store_true", help="开启调试模式")
    args = parser.parse_args()

    try:
        asyncio.run(run_cli(args.thread_id, args.model, args.debug))
    except KeyboardInterrupt:
        console.print("\n[yellow]程序已终止[/yellow]")


if __name__ == "__main__":
    main()