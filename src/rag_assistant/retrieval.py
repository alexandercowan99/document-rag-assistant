from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rag_assistant.chunking import TextChunk
from rag_assistant.embeddings import EmbeddedChunk


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and its similarity score."""

    chunk: TextChunk
    score: float


def retrieve_chunks(
    query_embedding: NDArray[np.float32],
    embedded_chunks: list[EmbeddedChunk],
    top_k: int = 5,
) -> list[SearchResult]:
    """Return the chunks most similar to a query embedding."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    if not embedded_chunks:
        return []

    chunk_matrix = np.vstack(
        [embedded_chunk.embedding for embedded_chunk in embedded_chunks]
    )

    if query_embedding.ndim != 1:
        raise ValueError("query_embedding must be one-dimensional")

    if chunk_matrix.shape[1] != query_embedding.shape[0]:
        raise ValueError(
            "Query and chunk embeddings must have matching dimensions"
        )

    similarity_scores = chunk_matrix @ query_embedding

    result_count = min(top_k, len(embedded_chunks))

    top_indices = np.argsort(similarity_scores)[::-1][:result_count]

    return [
        SearchResult(
            chunk=embedded_chunks[index].chunk,
            score=float(similarity_scores[index]),
        )
        for index in top_indices
    ]