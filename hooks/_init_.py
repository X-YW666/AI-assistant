# 所有钩子包入口
__version__ = "1.0.0"
__all__ = [
    "BaseHook",
    "SystemPromptHook",
    "DeepSeekReasoningHook",
    "MultimodalHook",
    "AsyncResultHook",
    "ContextCompressHook",
    "ToolMessageCompressHook"
]

# 批量导出所有钩子类（注意导入顺序：先导入基类，再导入子类）
from .hook_base import BaseHook
from .system_prompt_hook import SystemPromptHook
from .deepseek_reasoning_hook import DeepSeekReasoningHook
from .multimodal_hook import MultimodalHook
from .async_result_hook import AsyncResultHook
from .context_compress_hook import ContextCompressHook
from .tool_message_compress_hook import ToolMessageCompressHook