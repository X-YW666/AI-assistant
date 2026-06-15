# 自定义节点、边包入口
__version__ = "1.0.0"
__all__ = ["BaseCustomNode", "BaseCustomEdge"]

# 导出基类，简化外部导入
from .custom_base import BaseCustomNode, BaseCustomEdge