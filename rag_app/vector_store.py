import chromadb
from sentence_transformers import SentenceTransformer

from rag_app.config import settings
from rag_app.schemas import Chunk, RetrievedChunk

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model_name)
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    return get_model().encode(texts, normalize_embeddings=True).tolist()


def get_client():
    return chromadb.PersistentClient(path=settings.vector_db_path)


def get_collection():
    return get_client().get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[Chunk]) -> None:
    collection = get_collection()
    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embed([c.text for c in chunks]),
        metadatas=[{"source": c.source, "chunk_index": c.chunk_index} for c in chunks],
    )


def search(query: str, k: int) -> list[RetrievedChunk]:
    collection = get_collection()
    results = collection.query(query_embeddings=embed([query]), n_results=k)
    retrieved = []
    for chunk_id, text, meta, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunk = Chunk(
            chunk_id=chunk_id,
            source=meta["source"],
            chunk_index=meta["chunk_index"],
            text=text,
        )
        retrieved.append(RetrievedChunk(chunk=chunk, score=1 - distance))
    return retrieved


def reset_collection() -> None:
    client = get_client()
    try:
        client.delete_collection(settings.collection_name)
    except Exception:
        pass