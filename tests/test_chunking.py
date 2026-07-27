import pytest

from rag_assistant.chunking import chunk_document, chunk_documents
from rag_assistant.documents import Document

def test_short_document_creates_one_chunk() -> None:
    document = Document(
        source="example.txt",
        text="one two three four five",
    )

    chunks = chunk_document(
        document=document,
        chunk_size=10,
        overlap=2,
    )

    assert len(chunks) == 1
    assert chunks[0].text == "one two three four five"
    assert chunks[0].start_word == 0
    assert chunks[0].end_word == 5


def test_chunks_have_expected_overlap() -> None:
    document = Document(
        source="example.txt",
        text="one two three four five six seven eight",
    )

    chunks = chunk_document(
        document=document,
        chunk_size=5,
        overlap=2,
    )

    assert len(chunks) == 2

    assert chunks[0].text == "one two three four five"
    assert chunks[1].text == "four five six seven eight"


def test_chunk_preserves_source_metadata() -> None:
    document = Document(
        source="report.pdf",
        page_number=7,
        text="one two three four",
    )

    chunks = chunk_document(
        document=document,
        chunk_size=3,
        overlap=1,
    )

    assert chunks[0].source == "report.pdf"
    assert chunks[0].page_number == 7
    assert chunks[0].chunk_id == "report.pdf::page-7::chunk-0"


def test_chunk_documents_combines_results() -> None:
    documents = [
        Document(source="first.txt", text="one two"),
        Document(source="second.txt", text="three four"),
    ]

    chunks = chunk_documents(
        documents=documents,
        chunk_size=10,
        overlap=0,
    )

    assert len(chunks) == 2
    assert chunks[0].source == "first.txt"
    assert chunks[1].source == "second.txt"


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-1, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ],
)
def test_invalid_chunk_settings_raise_error(
    chunk_size: int,
    overlap: int,
) -> None:
    document = Document(
        source="example.txt",
        text="some example text",
    )

    with pytest.raises(ValueError):
        chunk_document(
            document=document,
            chunk_size=chunk_size,
            overlap=overlap,
        )