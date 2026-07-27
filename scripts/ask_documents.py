import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from rag_assistant.pipeline import RAGAssistant


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask questions about local documents."
    )

    parser.add_argument(
        "question",
        help="The question to ask about the documents.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of source chunks supplied to the language model.",
    )

    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_arguments()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to the local .env file."
        )

    model_name = os.getenv(
        "OPENAI_MODEL",
        "gpt-5.5",
    )

    assistant = RAGAssistant(
        document_directory=Path("data/raw"),
        model_name=model_name,
        top_k=args.top_k,
    )

    print("Indexing documents...")

    document_count, chunk_count = assistant.index_documents()

    print(
        f"Indexed {document_count} document units "
        f"and {chunk_count} chunks."
    )

    print("Retrieving evidence and generating answer...")

    generated_answer = assistant.ask(args.question)

    print("\n" + "=" * 80)
    print("ANSWER")
    print("=" * 80)
    print(generated_answer.text)

    print("\n" + "=" * 80)
    print("RETRIEVED SOURCES")
    print("=" * 80)

    for source_number, result in enumerate(
        generated_answer.sources,
        start=1,
    ):
        page_label = (
            result.chunk.page_number
            if result.chunk.page_number is not None
            else "N/A"
        )

        print(
            f"[S{source_number}] "
            f"{result.chunk.source}, "
            f"page {page_label}, "
            f"score {result.score:.4f}"
        )

        print(f"Chunk ID: {result.chunk.chunk_id}")


if __name__ == "__main__":
    main()