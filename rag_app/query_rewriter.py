from rag_app.llm_client import generate
from rag_app.schemas import ChatMessage

REWRITE_PROMPT = """مهمتك إعادة صياغة آخر سؤال من القارئة ليصبح سؤالًا مستقلًا يُفهم بدون المحادثة، لأنه سيُستخدم للبحث في مكتبتها.

القواعد:
1. إذا كان السؤال يشير إلى كتب ذُكرت في المحادثة، مثل "أيهم أقصر؟" أو "الثاني عن إيش؟"، فاكتب عناوين الكتب المقصودة كاملة كما وردت.
2. إذا كان السؤال يطلب كتبًا أخرى، مثل "وغيره؟"، فاكتب نوع الكتب المطلوب من المحادثة، واذكر أنها غير العناوين التي سبق ترشيحها.
3. إذا كان السؤال مفهومًا وحده أو عن موضوع جديد، فأعده كما هو دون أي تغيير.
4. لا تجب عن السؤال. اكتب السؤال فقط، بنفس لغته، دون أي شرح."""


def rewrite_question(question: str, history: list[ChatMessage]) -> str:
    """Turn a follow-up like "أيهم أقصر؟" into a question that names the books."""
    if not history:
        return question

    conversation = "\n".join(f"{m.role}: {m.content}" for m in history)
    messages = [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": f"المحادثة:\n{conversation}\n\nآخر سؤال:\n{question}"},
    ]
    return generate(messages, temperature=0) or question
