"""Thread-safe terminal I/O broker for REPL prompts and async background logs."""

from __future__ import annotations

import threading
from typing import Callable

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

    def __init__(
        self,
        display_prompt: str = DEFAULT_PROMPT,
        readline_prompt: str = DEFAULT_READLINE_PROMPT,
        reader: Callable[[str], str] | None = None,
    ):
        self._lock = threading.Lock()
        self.reader = reader
        self.display_prompt = display_prompt
        self.readline_prompt = readline_prompt
        self.cli_active = False

    def set_prompt(self, display_prompt: str, readline_prompt: str) -> None:
        self.display_prompt = display_prompt
        self.readline_prompt = readline_prompt

    def ask(self, prompt: str | None = None) -> str:
        with self._lock:
            active_prompt = self.readline_prompt if prompt is None else prompt
            return (self.reader or input)(active_prompt)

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
        print(self.display_prompt + line, end="", flush=True)
