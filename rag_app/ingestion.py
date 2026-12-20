import json
from pathlib import Path

from pypdf import PdfReader

from rag_app.config import settings
from rag_app.schemas import Chunk


def load_documents(folder: str) -> list[tuple[str, str]]:
    documents = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix in (".txt", ".md"):
            text = path.read_text(encoding="utf-8")
        elif path.suffix == ".pdf":
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            continue
        if text.strip():
            documents.append((path.name, text.strip()))
    return documents


def split_text(text: str, size: int, overlap: int) -> list[str]:
    pieces = []
    start = 0
    while start < len(text):
        end = start + size
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [p for p in pieces if p]


def build_chunks(documents: list[tuple[str, str]]) -> list[Chunk]:
    chunks = []
    for source, text in documents:
        for index, piece in enumerate(split_text(text, settings.chunk_size, settings.chunk_overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{source}-{index}",
                    source=source,
                    chunk_index=index,
                    text=piece,
                )
            )
    return chunks


def save_chunks(chunks: list[Chunk], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")


def run_ingestion() -> list[Chunk]:
    documents = load_documents(settings.documents_path)
    chunks = build_chunks(documents)
    save_chunks(chunks, settings.chunks_output_path)
    return chunks