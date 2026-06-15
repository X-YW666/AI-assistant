from langchain_core.messages import HumanMessage
from agent import agent


def print_welcome():
    print("=" * 50)
    print("  本地代码助手 My Claude Code")
    print("  输入问题对话，输入 exit 退出程序")
    print("=" * 50 + "\n")


def run_chat():
    print_welcome()
    # 存储完整对话历史
    messages = []

    while True:
        try:
            user_input = input("你 > ").strip()

            # 退出命令
            if user_input.lower() == "exit":
                print("\n程序已退出，再见！")
                break

            # 空输入跳过
            if not user_input:
                continue

            # 把用户消息加入历史
            messages.append(HumanMessage(content=user_input))

            print("\n助手思考中...")
            # 调用Agent执行（自动判断是否调用工具）
            result = agent.invoke({"messages": messages})

            # 更新对话历史
            messages = result["messages"]
            # 取出最新的AI回复
            ai_reply = messages[-1].content

            print(f"助手 > {ai_reply}\n")

        except KeyboardInterrupt:
            print("\n\n程序已中断退出")
            break
        except Exception as e:
            print(f"\n❌ 发生错误：{str(e)}\n")


if __name__ == "__main__":
    run_chat()