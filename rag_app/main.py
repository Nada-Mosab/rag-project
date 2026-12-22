import sys

from rag_app.ingestion import run_ingestion
from rag_app.llm_client import generate
from rag_app.memory import WindowMemory
from rag_app.prompt_builder import build_messages
from rag_app.query_rewriter import rewrite_question
from rag_app.retriever import format_context, retrieve
from rag_app.vector_store import add_chunks, reset_collection


def ingest() -> None:
    chunks = run_ingestion()
    add_chunks(chunks)
    print(f"Ingested {len(chunks)} chunks.")


def reset() -> None:
    reset_collection()
    print("Vector store cleared.")


def chat() -> None:
    memory = WindowMemory()
    print("MyShelf AI جاهز. اكتبي exit للخروج.")
    while True:
        question = input("\nأنتِ: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break

        history = memory.get_messages()
        full_question = rewrite_question(question, history)
        context = format_context(retrieve(full_question))
        answer = generate(build_messages(full_question, context, history))
        print(f"\nMyShelf: {answer}")

        memory.add("user", question)
        memory.add("assistant", answer)


COMMANDS = {"ingest": ingest, "chat": chat, "reset": reset}


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        print("Usage: python -m rag_app.main [ingest|chat|reset]")
        sys.exit(1)
    COMMANDS[sys.argv[1]]()