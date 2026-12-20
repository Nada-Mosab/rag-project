import json
from pathlib import Path

from rag_app.config import settings
from rag_app.schemas import ChatMessage


class WindowMemory:
    def __init__(self, window_size: int | None = None, path: str | None = None):
        self.window_size = window_size or settings.memory_window_size
        self.path = Path(path or settings.chat_history_path)
        self.messages: list[ChatMessage] = []
        self.load()

    def add(self, role: str, content: str) -> None:
        self.messages.append(ChatMessage(role=role, content=content))
        self.messages = self.messages[-self.window_size:]
        self.save()

    def get_messages(self) -> list[ChatMessage]:
        return list(self.messages)

    def clear(self) -> None:
        self.messages = []
        if self.path.exists():
            self.path.unlink()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = [m.model_dump() for m in self.messages]
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.messages = [ChatMessage(**m) for m in data][-self.window_size:]