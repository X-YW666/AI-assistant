import os
import subprocess
from langchain_core.tools import tool


def has_dangerous_cmd(command: str) -> bool:
    """过滤危险系统命令，防止误操作损坏电脑"""
    dangerous_keywords = [
        "rm -rf /", "format", "del /f /s /q",
        "rd /s /q", "shutdown /s", "taskkill /f /im explorer.exe",
        "reg delete", "format c:"
    ]
    return any(keyword in command.lower() for keyword in dangerous_keywords)


@tool
def bash(command: str, timeout: int = 30) -> str:
    """
    执行Windows PowerShell终端命令并返回结果
    参数:
        command: 要执行的命令字符串
        timeout: 命令超时时间，默认30秒
    """
    if has_dangerous_cmd(command):
        return "执行失败：检测到危险系统命令，已禁止执行。"
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="ignore"
        )
        # 拼接输出内容
        output = ""
        if result.stdout.strip():
            output += f"标准输出:\n{result.stdout.strip()}\n"
        if result.stderr.strip():
            output += f"错误输出:\n{result.stderr.strip()}"

        # 过长内容截断，避免撑爆模型上下文
        if len(output) > 4000:
            output = output[:4000] + "\n...(输出过长，已截断)"
        return output if output.strip() else "命令执行完成，无输出内容"

    except subprocess.TimeoutExpired:
        return f"命令执行超时，超过 {timeout} 秒"
    except Exception as e:
        return f"命令执行出错：{str(e)}"


@tool
def read_file(file_path: str) -> str:
    """读取指定路径的文本文件内容，支持相对路径和绝对路径"""
    try:
        if not os.path.exists(file_path):
            return f"错误：文件 {file_path} 不存在"
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if len(content) > 6000:
            return content[:6000] + "\n...(文件过长，已截断前6000字符)"
        return content
    except Exception as e:
        return f"读取文件失败：{str(e)}"


@tool
def write_file(file_path: str, content: str) -> str:
    """创建新文件并写入内容；文件已存在时会覆盖原有内容"""
    try:
        # 自动创建父目录
        dir_path = os.path.dirname(file_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"✅ 文件写入成功：{file_path}"
    except Exception as e:
        return f"❌ 写入文件失败：{str(e)}"


@tool
def list_directory(dir_path: str = ".") -> str:
    """列出指定目录下的所有文件和文件夹，默认查看当前项目目录"""
    try:
        if not os.path.exists(dir_path):
            return f"错误：目录 {dir_path} 不存在"
        items = os.listdir(dir_path)
        result = []
        for item in items:
            full_path = os.path.join(dir_path, item)
            if os.path.isdir(full_path):
                result.append(f"[文件夹] {item}/")
            else:
                result.append(f"[文件] {item}")
        return "\n".join(result)
    except Exception as e:
        return f"列出目录失败：{str(e)}"


# 工具总列表，会绑定给大模型使用
tools = [bash, read_file, write_file, list_directory]