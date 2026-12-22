from rag_app.config import settings
from rag_app.keyword_search import sort_with_keywords
from rag_app.schemas import RetrievedChunk
from rag_app.vector_store import search


def retrieve(question: str, k: int | None = None) -> list[RetrievedChunk]:
        results = search(question, 50)
        return sort_with_keywords(question, results)[: k or settings.top_k]


def format_context(results: list[RetrievedChunk]) -> str:
    if not results:
        return ""
    parts = []
    for i, r in enumerate(results, start=1):
        parts.append(f"[{i}] (source: {r.chunk.source})\n{r.chunk.text}")
    return "\n\n".join(parts)