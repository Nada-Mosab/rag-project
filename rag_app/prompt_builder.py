from pathlib import Path

from rag_app.config import settings
from rag_app.schemas import ChatMessage


def load_system_prompt() -> str:
    return Path(settings.system_prompt_path).read_text(encoding="utf-8").strip()


def build_user_message(question: str, context: str) -> str:
    if not context:
        context = "(لا يوجد سياق متاح)"
    return f"السياق:\n{context}\n\nالسؤال:\n{question}"


def build_messages(question: str, context: str, history: list[ChatMessage]) -> list[dict]:
    messages = [{"role": "system", "content": load_system_prompt()}]
    for m in history:
        messages.append({"role": m.role, "content": m.content})
    messages.append({"role": "user", "content": build_user_message(question, context)})
    return messages