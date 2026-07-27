import numpy as np
import pytest

from rag_assistant.chunking import TextChunk
from rag_assistant.embeddings import EmbeddedChunk
from rag_assistant.retrieval import retrieve_chunks


def create_embedded_chunk(
    chunk_id: str,
    embedding: list[float],
) -> EmbeddedChunk:
    chunk = TextChunk(
        chunk_id=chunk_id,
        source="example.txt",
        text=f"Text for {chunk_id}",
        page_number=None,
        start_word=0,
        end_word=3,
    )

    return EmbeddedChunk(
        chunk=chunk,
        embedding=np.array(embedding, dtype=np.float32),
    )


def test_retrieve_chunks_returns_highest_score_first() -> None:
    embedded_chunks = [
        create_embedded_chunk("chunk-a", [1.0, 0.0]),
        create_embedded_chunk("chunk-b", [0.0, 1.0]),
        create_embedded_chunk("chunk-c", [0.8, 0.2]),
    ]

    query_embedding = np.array(
        [1.0, 0.0],
        dtype=np.float32,
    )

    results = retrieve_chunks(
        query_embedding=query_embedding,
        embedded_chunks=embedded_chunks,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "chunk-a"
    assert results[1].chunk.chunk_id == "chunk-c"
    assert results[0].score == pytest.approx(1.0)


def test_top_k_larger_than_corpus_returns_all_chunks() -> None:
    embedded_chunks = [
        create_embedded_chunk("chunk-a", [1.0, 0.0]),
        create_embedded_chunk("chunk-b", [0.0, 1.0]),
    ]

    query_embedding = np.array(
        [1.0, 0.0],
        dtype=np.float32,
    )

    results = retrieve_chunks(
        query_embedding=query_embedding,
        embedded_chunks=embedded_chunks,
        top_k=10,
    )

    assert len(results) == 2


def test_empty_chunk_collection_returns_empty_list() -> None:
    query_embedding = np.array(
        [1.0, 0.0],
        dtype=np.float32,
    )

    results = retrieve_chunks(
        query_embedding=query_embedding,
        embedded_chunks=[],
    )

    assert results == []


def test_non_positive_top_k_raises_error() -> None:
    query_embedding = np.array(
        [1.0, 0.0],
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        retrieve_chunks(
            query_embedding=query_embedding,
            embedded_chunks=[],
            top_k=0,
        )


def test_mismatched_embedding_dimensions_raise_error() -> None:
    embedded_chunks = [
        create_embedded_chunk("chunk-a", [1.0, 0.0]),
    ]

    query_embedding = np.array(
        [1.0, 0.0, 0.0],
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        retrieve_chunks(
            query_embedding=query_embedding,
            embedded_chunks=embedded_chunks,
        )