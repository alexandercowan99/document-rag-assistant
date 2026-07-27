from pathlib import Path

from rag_assistant.chunking import chunk_documents
from rag_assistant.documents import load_documents
from rag_assistant.embeddings import EmbeddedChunk, TextEmbedder
from rag_assistant.generation import AnswerGenerator, GeneratedAnswer
from rag_assistant.retrieval import retrieve_chunks


class RAGAssistant:
    """Index local documents and answer questions about them."""

    def __init__(
        self,
        document_directory: Path,
        model_name: str,
        top_k: int = 3,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        self.document_directory = document_directory
        self.top_k = top_k

        self.embedder = TextEmbedder()
        self.generator = AnswerGenerator(model_name=model_name)

        self.embedded_chunks: list[EmbeddedChunk] = []

    def index_documents(self) -> tuple[int, int]:
        """Load, chunk and embed all supported documents."""

        documents = load_documents(self.document_directory)

        if not documents:
            raise ValueError(
                "No supported document content was found in "
                f"{self.document_directory}"
            )

        chunks = chunk_documents(documents)

        if not chunks:
            raise ValueError(
                "The documents were loaded but produced no text chunks"
            )

        self.embedded_chunks = self.embedder.embed_chunks(chunks)

        return len(documents), len(chunks)

    def ask(self, question: str) -> GeneratedAnswer:
        """Retrieve relevant chunks and generate a grounded answer."""

        if not self.embedded_chunks:
            raise RuntimeError(
                "Documents must be indexed before asking a question"
            )

        query_embedding = self.embedder.embed_query(question)

        results = retrieve_chunks(
            query_embedding=query_embedding,
            embedded_chunks=self.embedded_chunks,
            top_k=self.top_k,
        )

        return self.generator.generate_answer(
            question=question,
            results=results,
        )