import argparse
from pathlib import Path

from rag_assistant.chunking import chunk_documents
from rag_assistant.documents import load_documents
from rag_assistant.embeddings import TextEmbedder
from rag_assistant.retrieval import retrieve_chunks


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search document chunks using semantic similarity."
    )

    parser.add_argument(
        "query",
        help="The question or search query.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of matching chunks to return.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    document_directory = Path("data/raw")

    print("Loading documents...")
    documents = load_documents(document_directory)

    print("Creating chunks...")
    chunks = chunk_documents(documents)

    print("Loading embedding model...")
    embedder = TextEmbedder()

    print("Creating chunk embeddings...")
    embedded_chunks = embedder.embed_chunks(chunks)

    print("Embedding query...")
    query_embedding = embedder.embed_query(args.query)

    results = retrieve_chunks(
        query_embedding=query_embedding,
        embedded_chunks=embedded_chunks,
        top_k=args.top_k,
    )

    print(f"\nQuery: {args.query}")
    print(f"Results returned: {len(results)}")

    for position, result in enumerate(results, start=1):
        print("\n" + "=" * 80)
        print(f"Result: {position}")
        print(f"Similarity score: {result.score:.4f}")
        print(f"Source: {result.chunk.source}")
        print(f"Page: {result.chunk.page_number}")
        print(f"Chunk ID: {result.chunk.chunk_id}")
        print("-" * 80)
        print(result.chunk.text[:800])


if __name__ == "__main__":
    main()