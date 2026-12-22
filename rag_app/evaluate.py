import time

from rag_app.config import settings
from rag_app.llm_client import generate
from rag_app.prompt_builder import build_messages
from rag_app.query_rewriter import rewrite_question
from rag_app.retriever import format_context, retrieve
from rag_app.schemas import ChatMessage

# Each question with the books that suit it, chosen from the cards before running the search.
QUESTIONS = [
    ("أبغى رواية حزينة", ["magdulin", "tantoureya", "white_nights"]),
    ("وش عندي عن المال؟", ["rich_dad_poor_dad", "richest_man_in_babylon"]),
    ("أبغى قصة عن السفر عبر الزمن", ["time_machine"]),
    ("أبغى قصة أشباح مخيفة", ["haunted_man"]),
    ("رواية عن فلسطين واللجوء", ["tantoureya"]),
    ("أبغى شعر بالإنجليزي", ["book_of_my_thoughts"]),
    ("رواية عن حب الكتب والمكتبات", ["herb_square_bookshop"]),
    ("وش عندي من الأدب الروسي؟", ["white_nights"]),
    ("مذكرات كاتب عن أبوه بعد وفاته", ["invention_of_solitude"]),
    ("أبغى رواية فلسفية", ["picture_of_dorian_gray", "unbearable_lightness_of_being", "maze_of_the_worshipper"]),
]

SAD_BOOKS = ["ماجدولين – مصطفى لطفي المنفلوطي", "درويشة ورق – هالة البشبيشي", "اختراع العزلة – بول أوستر"]
MONEY_BOOKS = ["الأب الغني والأب الفقير – روبرت كيوساكي", "أغنى رجل في بابل – جورج كلاسون"]
DEEP_BOOKS = ["متاهة العابد – محمد الغرباوي", "كائن لا تحتمل خفته – ميلان كونديرا", "صورة دوريان جراي – أوسكار وايلد"]

# First question, books recommended for it, follow-up question, and what the answer should say.
FOLLOW_UPS = [
    ("أبغى رواية حزينة", SAD_BOOKS, "أيهم أقصر؟", "درويشة ورق، 194 صفحة"),
    ("أبغى رواية حزينة", SAD_BOOKS, "وأيهم أسهل في القراءة؟", "درويشة ورق، سهل إلى متوسط"),
    ("أبغى رواية حزينة", SAD_BOOKS, "مين كاتب الثاني؟", "هالة البشبيشي"),
    ("وش عندي عن المال؟", MONEY_BOOKS, "أيهم أقصر؟", "أغنى رجل في بابل، 176 صفحة"),
    ("أبغى رواية فلسفية", DEEP_BOOKS, "مين أطولهم؟", "كائن لا تحتمل خفته، 319 صفحة"),
]
PAUSE_SECONDS = 30  # keeps the questions under Groq's limit per minute


def check(question: str, expected: list[str]) -> int:
    """Search for one question, print what was found, and return how many expected books came back."""
    found = [result.chunk.source.removesuffix(".txt") for result in retrieve(question)]
    missing = [book for book in expected if book not in found]
    print(f"{len(expected) - len(missing)}/{len(expected)}  {question}")
    if missing:
        print(f"      missing: {', '.join(missing)}")
    return len(expected) - len(missing)


def ask_follow_up(first: str, books: list[str], question: str, expected: str) -> None:
    """Run a follow-up through the same steps as the chat, and print each step."""
    recommended = "\n".join(f"{i}. **{book}**" for i, book in enumerate(books, start=1))
    history = [
        ChatMessage(role="user", content=first),
        ChatMessage(role="assistant", content=f"أقترح عليك:\n{recommended}"),
    ]
    full_question = rewrite_question(question, history)
    results = retrieve(full_question)
    answer = generate(build_messages(full_question, format_context(results), history))
    print(f"\n{question}\n   rewritten: {full_question}")
    print(f"   found:     {', '.join(r.chunk.source.removesuffix('.txt') for r in results)}")
    print(f"   expected:  {expected}\n   answer:    {answer}")


def main() -> None:
    print(f"Search check (top {settings.top_k} books)\n")
    hits = sum(check(question, expected) for question, expected in QUESTIONS)
    total = sum(len(expected) for _, expected in QUESTIONS)
    print(f"\nFound {hits} of {total} suitable books ({hits / total:.0%})")

    print("\nFollow-up questions (compare each answer with the expected one):")
    for number, follow_up in enumerate(FOLLOW_UPS):
        if number:
            time.sleep(PAUSE_SECONDS)
        ask_follow_up(*follow_up)


if __name__ == "__main__":
    main()
