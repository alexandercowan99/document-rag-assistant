from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from rag_assistant.chunking import TextChunk


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class EmbeddedChunk:
    """A text chunk paired with its numeric embedding."""

    chunk: TextChunk
    embedding: NDArray[np.float32]


class TextEmbedder:
    """Create embeddings for document chunks and user queries."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self.model = SentenceTransformer(model_name)

    def embed_chunks(
        self,
        chunks: list[TextChunk],
    ) -> list[EmbeddedChunk]:
        """Create one normalised embedding for every text chunk."""

        if not chunks:
            return []

        chunk_texts = [chunk.text for chunk in chunks]

        embeddings = self.model.encode_document(
            chunk_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return [
            EmbeddedChunk(
                chunk=chunk,
                embedding=embedding.astype(np.float32),
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

    def embed_query(
        self,
        query: str,
    ) -> NDArray[np.float32]:
        """Create a normalised embedding for a user query."""

        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("query cannot be empty")

        embedding = self.model.encode_query(
            cleaned_query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embedding.astype(np.float32)