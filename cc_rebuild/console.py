"""Thread-safe terminal I/O broker for REPL prompts and async background logs."""

from __future__ import annotations

import threading

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .commands import TurnResult

try:
    import readline

    readline.parse_and_bind("set bind-tty-special-chars off")
    READLINE_AVAILABLE = True
except ImportError:
    READLINE_AVAILABLE = False

DEFAULT_PROMPT = "\033[36mcc >> \033[0m"
# \001/\002 tell Readline that ANSI escape codes have zero display width.
DEFAULT_READLINE_PROMPT = "\001\033[36m\002cc >> \001\033[0m\002"


class ConsoleBroker:
    """Serialize REPL prompts, permission questions, and background prints."""

    def __init__(self):
        """在终端提问时串行读取输入。"""
        self._lock = threading.Lock()
        self.cli_active = False

    def ask(self, prompt: str = DEFAULT_READLINE_PROMPT) -> str:
        """读取一行命令或权限确认。"""
        with self._lock:
            return input(prompt)

    def show_result(self, result: TurnResult) -> None:
        """单次命令、交互和后台唤醒共用同一套结果展示规则。"""
        if result.text:
            self.emit(result.text)
        if result.reason and result.reason not in result.text:
            self.emit(f"[{result.status}] {result.reason}")

    def emit(self, text: str) -> None:
        """Print cleanly even when called from a background thread during REPL input."""
        if threading.current_thread() is threading.main_thread() or not self.cli_active:
            print(text)
            return
        line = ""
        if READLINE_AVAILABLE:
            try:
                line = readline.get_line_buffer()
            except Exception:
                line = ""
        print(f"\r\033[K{text}")
        print(DEFAULT_PROMPT + line, end="", flush=True)
