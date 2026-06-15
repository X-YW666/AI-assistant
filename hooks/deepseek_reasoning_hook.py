import os
import copy
from hook_base import BaseHook
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage, BaseMessage


class DeepSeekReasoningHook(BaseHook):

    async def run(self, msg_list: list, extra: dict, n_msg: BaseMessage = None):
        # 仅在 before_invoke 阶段，且上一条消息是工具返回时执行
        if n_msg is not None or len(msg_list) < 2 or not isinstance(msg_list[-1], ToolMessage):
            return msg_list

        # 安全获取llm对象，避免AttributeError
        llm = extra.get("_llm")
        if not llm or not hasattr(llm, "model") or llm.model != "deepseek-v4-pro":
            return msg_list

        # 找到触发工具调用的那条AI消息，补充推理标记
        last_ai_msg = None
        for m in reversed(msg_list):
            if isinstance(m, AIMessage) and m.tool_calls:
                last_ai_msg = m
                break

        if last_ai_msg:
            last_ai_msg.additional_kwargs["set_add_reasoning"] = True
            print(f"[DeepSeekHook] 已补充推理标记，消息ID: {getattr(last_ai_msg, 'id', 'unknown')}")

        return msg_list