import re

import streamlit as st

from rag_app.ingestion import run_ingestion
from rag_app.llm_client import generate
from rag_app.memory import WindowMemory
from rag_app.prompt_builder import build_messages
from rag_app.query_rewriter import rewrite_question
from rag_app.retriever import format_context, retrieve
from rag_app.vector_store import add_chunks, get_collection

EXAMPLES = ["أبغى رواية حزينة", "رشّح لي كتابًا قصيرًا وسهلًا", "وش عندي عن المال؟"]
AVATARS = {"user": ":material/person:", "assistant": ":material/menu_book:"}

RTL_STYLE = """
<style>
.stMain, .stSidebar, .stBottom { direction: rtl; }
.stMain p, .stMain li, .stMain h1, .stSidebar p { text-align: right; }
.stMain ul, .stMain ol { padding-right: 1.5rem; padding-left: 0; }
.stChatMessage:has([aria-label="Chat message from user"]) { background: #F1EADD; }
.stChatInput textarea { direction: rtl; text-align: right; }
</style>
"""


def read_card(text: str) -> dict[str, str]:
    """Turn a book card into a dict, e.g. {"العنوان": "ماجدولين", ...}."""
    lines = [line.split(":", 1) for line in text.splitlines() if ":" in line]
    return {key.strip(): value.strip() for key, value in lines}


def clean_citations(answer: str) -> str:
    """The model sometimes writes 【4】 instead of [4]."""
    return re.sub(r"\s*【(\d+)[^】]*】", r" [\1]", answer)


def ask(question: str) -> dict:
    """Run the same RAG steps as the CLI, showing each step on the page."""
    memory = st.session_state.memory
    with st.status("أبحث في مكتبتك...") as status:
        history = memory.get_messages()
        full_question = rewrite_question(question, history)
        if full_question != question:
            st.write(f"فهمت سؤالك: {full_question}")
        results = retrieve(full_question)
        st.write(f"لقيت أقرب {len(results)} كتب لسؤالك")
        status.update(label="أكتب الرد...")
        messages = build_messages(full_question, format_context(results), history)
        answer = clean_citations(generate(messages))
        st.write("كتبت الرد من هذه الكتب فقط")
        status.update(label="تم", state="complete")

    memory.add("user", question)
    memory.add("assistant", answer)

    books = []
    for number, result in enumerate(results, start=1):
        card = read_card(result.chunk.text)
        books.append({
            "number": number,
            "title": card.get("العنوان", result.chunk.source),
            "author": card.get("المؤلف", ""),
            "score": result.score,
            "keywords": result.keyword_score,
            "used": f"[{number}]" in answer,
        })
    understood = full_question if full_question != question else ""
    return {"role": "assistant", "content": answer, "books": books, "understood": understood}


def show_message(message: dict) -> None:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        if message.get("understood"):
            st.caption(f"فهمت سؤالك: {message['understood']}")
        st.markdown(message["content"])
        if message.get("books"):
            with st.expander("الكتب اللي رجع لها البحث"):
                st.caption("البحث يجيب أقرب الكتب، ثم يقرأ المساعد بطاقاتها ويختار منها الأنسب لسؤالك.")
                for book in message["books"]:
                    used = " :green-badge[مذكور في الرد]" if book["used"] else ""
                    st.markdown(f"**[{book['number']}] {book['title']}**{used}")
                    meaning = book["score"] - book["keywords"]
                    st.caption(
                        f"{book['author']} · الدرجة {book['score']:.2f}"
                        f" (المعنى {meaning:.2f} + الكلمات {book['keywords']:.2f})"
                    )


st.set_page_config(page_title="MyShelf AI", page_icon=":material/menu_book:")
st.html(RTL_STYLE)

if "memory" not in st.session_state:
    st.session_state.memory = WindowMemory()
    st.session_state.messages = [m.model_dump() for m in st.session_state.memory.get_messages()]

book_count = get_collection().count()

with st.sidebar:
    st.metric("كتب في المكتبة", book_count)
    if st.button("محادثة جديدة", icon=":material/add_comment:", width="stretch"):
        st.session_state.memory.clear()
        st.session_state.messages = []
        st.rerun()
    if st.button("تحديث الكتب", icon=":material/sync:", width="stretch"):
        with st.spinner("أقرأ بطاقات الكتب..."):
            add_chunks(run_ingestion())
        st.rerun()

st.title("MyShelf AI")
st.write("اسأليني عن كتبك، أو قولي لي وش مزاجك وأرشّح لك من رفّك.")

if book_count == 0:
    st.info("المكتبة فاضية. اضغطي «تحديث الكتب» من القائمة الجانبية.")
    st.stop()

for message in st.session_state.messages:
    show_message(message)

question = st.chat_input("اكتبي سؤالك هنا")

if not st.session_state.messages and not question:
    question = st.pills("جرّبي تسألين:", EXAMPLES)

if question:
    show_message({"role": "user", "content": question})
    try:
        reply = ask(question)
    except Exception as error:
        st.error("ما قدرت أكمل الرد. تأكدي من الإنترنت ومن مفتاح Groq، ثم أعيدي السؤال.")
        st.caption(str(error))
        st.stop()
    st.session_state.messages += [{"role": "user", "content": question}, reply]
    st.rerun()
