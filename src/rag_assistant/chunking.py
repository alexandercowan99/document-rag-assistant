from dataclasses import dataclass

from rag_assistant.documents import Document

@dataclass(frozen=True)
class TextChunk:

    chunk_id: str
    source: str
    text: str
    page_number: int | None
    start_word: int
    end_word: int

def chunk_document(
    document: Document,
    chunk_size: int = 200,
    overlap: int = 40,
) -> list[TextChunk]:
    """Split one document into overlapping word-based chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = document.text.split()

    if not words:
        return []

    step_size = chunk_size - overlap
    chunks: list[TextChunk] = []

    for chunk_number, start_word in enumerate(
        range(0, len(words), step_size)
    ):
        end_word = min(start_word + chunk_size, len(words))
        chunk_words = words[start_word:end_word]

        page_label = (
            f"page-{document.page_number}"
            if document.page_number is not None
            else "no-page"
        )

        chunk_id = (
            f"{document.source}::{page_label}::chunk-{chunk_number}"
        )

        chunks.append(
            TextChunk(
                chunk_id=chunk_id,
                source=document.source,
                page_number=document.page_number,
                text=" ".join(chunk_words),
                start_word=start_word,
                end_word=end_word,
            )
        )

        if end_word == len(words):
            break

    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 200,
    overlap: int = 40,
) -> list[TextChunk]:
    """Split multiple documents into chunks."""

    chunks: list[TextChunk] = []

    for document in documents:
        chunks.extend(
            chunk_document(
                document=document,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

    return chunks