# custom/custom_base.py
from typing import Any, Dict
from langgraph.graph import StateGraph


class BaseCustomNode:
    """自定义节点基类"""

    def __init__(self, conf: Dict = None):
        self.conf = conf or {}

    def run(self, state: Any):
        raise NotImplementedError("请在子类中实现run方法")


class BaseCustomEdge:
    """自定义边基类"""

    def __init__(self, conf: Dict = None):
        self.conf = conf or {}

    def route(self, state: Any):
        raise NotImplementedError("请在子类中实现route方法")