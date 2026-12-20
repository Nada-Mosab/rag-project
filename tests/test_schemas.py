import pytest
from pydantic import ValidationError

from rag_app.schemas import ChatMessage, Chunk


def test_valid_chunk():
    chunk = Chunk(chunk_id="a.txt-0", source="a.txt", chunk_index=0, text="نص")
    assert chunk.source == "a.txt"


def test_empty_chunk_text_rejected():
    with pytest.raises(ValidationError):
        Chunk(chunk_id="a.txt-0", source="a.txt", chunk_index=0, text="")


def test_negative_index_rejected():
    with pytest.raises(ValidationError):
        Chunk(chunk_id="a.txt-0", source="a.txt", chunk_index=-1, text="نص")


def test_invalid_role_rejected():
    with pytest.raises(ValidationError):
        ChatMessage(role="admin", content="مرحبا")