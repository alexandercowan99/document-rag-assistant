from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_FILE_TYPES = {".pdf", ".txt", ".md"}

@dataclass(frozen=True)
class Document:
    """A piece of text loaded from a source document."""

    source: str
    text: str
    page_number: int | None = None

def load_pdf(path: Path) -> list[Document]:
    """Load each non-empty PDF page as a separate Document."""

    reader = PdfReader(path)
    documents: list[Document] = []

    for page_index, page in enumerate(reader.pages):
        extracted_text = page.extract_text() or ""
        cleaned_text = extracted_text.strip()

        if not cleaned_text:
            continue

        documents.append(
            Document(
                source=path.name,
                page_number=page_index + 1,
                text=cleaned_text,
            )
        )

    return documents

def load_text_file(path: Path) -> list[Document]:
    """Load a plain-text or Markdown file as one Document."""

    text = path.read_text(encoding="utf-8").strip()

    if not text:
        return []

    return [
        Document(
            source=path.name,
            page_number=None,
            text=text,
        )
    ]

def load_documents(directory: Path) -> list[Document]:
    """Load all supported documents from a directory."""

    if not directory.exists():
        raise FileNotFoundError(f"Document directory does not exist: {directory}")

    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory: {directory}")

    documents: list[Document] = []

    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()

        if suffix not in SUPPORTED_FILE_TYPES:
            continue

        if suffix == ".pdf":
            documents.extend(load_pdf(path))
        else:
            documents.extend(load_text_file(path))

    return documents