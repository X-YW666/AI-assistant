# hooks/hook_base.py
from typing import List, Dict, Any
from langchain_core.messages import BaseMessage

class BaseHook:
    """所有钩子的基类，定义通用接口"""
    def __init__(self, conf: Dict = None):
        self.conf = conf or {}

    async def before_invoke(self, messages: List[BaseMessage], extra: Dict = None) -> List[BaseMessage]:
        """模型调用前执行的钩子"""
        return messages

    async def after_invoke(self, messages: List[BaseMessage], extra: Dict = None) -> List[BaseMessage]:
        """模型调用后执行的钩子"""
        return messages