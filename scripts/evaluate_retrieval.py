import argparse
import json
from pathlib import Path

from rag_assistant.chunking import chunk_documents
from rag_assistant.documents import load_documents
from rag_assistant.embeddings import TextEmbedder
from rag_assistant.retrieval import SearchResult, retrieve_chunks


DEFAULT_DOCUMENT_DIRECTORY = Path("data/raw")
DEFAULT_EVALUATION_FILE = Path(
    "data/evaluation/retrieval_cases.json"
)


def parse_arguments() -> argparse.Namespace:
    """Read command-line evaluation settings."""

    parser = argparse.ArgumentParser(
        description="Evaluate semantic retrieval against known passages."
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of retrieved chunks considered for each question.",
    )

    parser.add_argument(
        "--evaluation-file",
        type=Path,
        default=DEFAULT_EVALUATION_FILE,
        help="Path to the JSON evaluation cases.",
    )

    return parser.parse_args()


def load_evaluation_cases(
    path: Path,
) -> list[dict[str, str]]:
    """Load and validate retrieval evaluation cases."""

    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation file does not exist: {path}"
        )

    raw_cases = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(raw_cases, list):
        raise ValueError(
            "The evaluation file must contain a JSON list"
        )

    required_fields = {
        "question",
        "expected_source",
        "expected_text",
    }

    validated_cases: list[dict[str, str]] = []

    for case_number, case in enumerate(raw_cases, start=1):
        if not isinstance(case, dict):
            raise ValueError(
                f"Evaluation case {case_number} must be an object"
            )

        missing_fields = required_fields - case.keys()

        if missing_fields:
            missing_text = ", ".join(sorted(missing_fields))

            raise ValueError(
                f"Evaluation case {case_number} is missing: "
                f"{missing_text}"
            )

        validated_case = {
            field: str(case[field]).strip()
            for field in required_fields
        }

        if not all(validated_case.values()):
            raise ValueError(
                f"Evaluation case {case_number} contains "
                "an empty value"
            )

        validated_cases.append(validated_case)

    if not validated_cases:
        raise ValueError("No evaluation cases were provided")

    return validated_cases


def find_relevant_rank(
    results: list[SearchResult],
    expected_source: str,
    expected_text: str,
) -> int | None:
    """Return the rank of the first matching source passage."""

    expected_text_lower = expected_text.lower()

    for rank, result in enumerate(results, start=1):
        source_matches = (
            result.chunk.source == expected_source
        )

        text_matches = (
            expected_text_lower
            in result.chunk.text.lower()
        )

        if source_matches and text_matches:
            return rank

    return None


def main() -> None:
    args = parse_arguments()

    if args.top_k <= 0:
        raise ValueError("top-k must be greater than zero")

    cases = load_evaluation_cases(args.evaluation_file)

    print("Loading and chunking documents...")

    documents = load_documents(
        DEFAULT_DOCUMENT_DIRECTORY
    )

    chunks = chunk_documents(documents)

    print("Creating document embeddings...")

    embedder = TextEmbedder()
    embedded_chunks = embedder.embed_chunks(chunks)

    hits = 0
    reciprocal_rank_total = 0.0

    for case_number, case in enumerate(cases, start=1):
        query_embedding = embedder.embed_query(
            case["question"]
        )

        results = retrieve_chunks(
            query_embedding=query_embedding,
            embedded_chunks=embedded_chunks,
            top_k=args.top_k,
        )

        relevant_rank = find_relevant_rank(
            results=results,
            expected_source=case["expected_source"],
            expected_text=case["expected_text"],
        )

        print("\n" + "=" * 80)
        print(f"Case {case_number}: {case['question']}")

        if relevant_rank is not None:
            hits += 1
            reciprocal_rank_total += 1 / relevant_rank

            print(
                f"PASS — relevant passage found at "
                f"rank {relevant_rank}"
            )
        else:
            print(
                f"FAIL — relevant passage was not found "
                f"in the top {args.top_k}"
            )

            print("\nRetrieved chunks:")

            for rank, result in enumerate(results, start=1):
                print(
                    f"  {rank}. {result.chunk.source}, "
                    f"page {result.chunk.page_number}, "
                    f"score {result.score:.4f}"
                )

    case_count = len(cases)
    hit_rate = hits / case_count
    mean_reciprocal_rank = (
        reciprocal_rank_total / case_count
    )

    print("\n" + "=" * 80)
    print("RETRIEVAL EVALUATION")
    print("=" * 80)
    print(f"Cases: {case_count}")
    print(f"Hits: {hits}")
    print(f"Hit rate at {args.top_k}: {hit_rate:.2%}")
    print(
        "Mean reciprocal rank: "
        f"{mean_reciprocal_rank:.3f}"
    )


if __name__ == "__main__":
    main()