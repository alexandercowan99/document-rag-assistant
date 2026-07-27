from pathlib import Path

import pytest

from rag_assistant.documents import load_documents, load_text_file


def test_load_text_file(tmp_path: Path) -> None:
    document_path = tmp_path / "example.txt"
    document_path.write_text(
        "This is an example document.",
        encoding="utf-8",
    )

    documents = load_text_file(document_path)

    assert len(documents) == 1
    assert documents[0].source == "example.txt"
    assert documents[0].page_number is None
    assert documents[0].text == "This is an example document."


def test_load_empty_text_file_returns_empty_list(
    tmp_path: Path,
) -> None:
    document_path = tmp_path / "empty.txt"
    document_path.write_text("   ", encoding="utf-8")

    documents = load_text_file(document_path)

    assert documents == []


def test_load_documents_ignores_unsupported_files(
    tmp_path: Path,
) -> None:
    supported_path = tmp_path / "notes.md"
    unsupported_path = tmp_path / "image.jpg"

    supported_path.write_text(
        "Useful Markdown content.",
        encoding="utf-8",
    )
    unsupported_path.write_text(
        "Not really an image.",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].source == "notes.md"


def test_load_documents_raises_for_missing_directory(
    tmp_path: Path,
) -> None:
    missing_directory = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        load_documents(missing_directory)