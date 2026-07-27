from pathlib import Path

from rag_assistant.chunking import chunk_documents
from rag_assistant.documents import load_documents


def main() -> None:
    document_directory = Path("data/raw")

    documents = load_documents(document_directory)
    chunks = chunk_documents(documents)

    print(f"Loaded document units: {len(documents)}")
    print(f"Created chunks: {len(chunks)}")

    for chunk in chunks[:3]:
        print("\n" + "=" * 80)
        print(f"Chunk ID: {chunk.chunk_id}")
        print(f"Source: {chunk.source}")
        print(f"Page: {chunk.page_number}")
        print(f"Word range: {chunk.start_word}-{chunk.end_word}")
        print("-" * 80)
        print(chunk.text[:500])


if __name__ == "__main__":
    main()