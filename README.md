# Document RAG Assistant

[![Tests](https://github.com/alexandercowan99/document-rag-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/alexandercowan99/document-rag-assistant/actions/workflows/tests.yml)

A retrieval-augmented generation application that answers questions about local PDF, Markdown and text documents using semantic retrieval, an LLM and traceable source citations.

The project was built to demonstrate the individual stages of a RAG pipeline rather than hiding the underlying behaviour behind a large orchestration framework.

## Features

- PDF, Markdown and plain-text document loading
- Page and source metadata preservation
- Overlapping word-based text chunking
- Sentence Transformer document and query embeddings
- Cosine-similarity semantic retrieval
- OpenAI Responses API answer generation
- Grounded answers with numbered source references
- Streamlit chat interface
- Retrieval evaluation using hit rate and mean reciprocal rank
- Unit tests with a fake API client
- GitHub Actions continuous integration

## Architecture

```mermaid
flowchart LR
    A[PDF, Markdown and text files] --> B[Document loading]
    B --> C[Overlapping text chunks]
    C --> D[Chunk embeddings]
    D --> E[Stored in memory]

    Q[User question] --> F[Query embedding]
    F --> G[Similarity search]
    E --> G
    G --> H[Top matching chunks]
    H --> I[LLM prompt with evidence]
    Q --> I
    I --> J[Grounded answer with citations]
```

The pipeline has three broad stages:

1. **Ingestion:** documents are loaded, divided into chunks and embedded.
2. **Retrieval:** the question is embedded and compared with the stored chunk embeddings.
3. **Generation:** the strongest retrieved chunks are supplied to an LLM as evidence for the final answer.

## Project structure

```text
document-rag-assistant/
├── data/
│   ├── evaluation/
│   │   └── retrieval_cases.json
│   └── raw/
├── scripts/
│   ├── ask_documents.py
│   ├── evaluate_retrieval.py
│   ├── inspect_chunks.py
│   └── search_chunks.py
├── src/
│   └── rag_assistant/
│       ├── __init__.py
│       ├── chunking.py
│       ├── documents.py
│       ├── embeddings.py
│       ├── generation.py
│       ├── pipeline.py
│       └── retrieval.py
├── tests/
├── .env.example
├── .gitignore
├── pyproject.toml
├── streamlit_app.py
└── README.md
```

## Technology

- Python
- PyTorch
- Sentence Transformers
- NumPy
- OpenAI Responses API
- pypdf
- Streamlit
- pytest
- GitHub Actions

## Local setup

### 1. Clone the repository

```bash
git clone https://github.com/alexandercowan99/document-rag-assistant.git
cd document-rag-assistant
```

### 2. Create and activate a virtual environment

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the project

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### 4. Configure the environment

Copy the example file:

```bash
cp .env.example .env
```

Then add an OpenAI API key:

```env
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=gpt-5.5
```

The `.env` file is excluded from version control and must not be committed.

### 5. Add documents

Place non-sensitive files inside:

```text
data/raw/
```

Supported file formats are:

- `.pdf`
- `.txt`
- `.md`

Text must be extractable from PDFs. Image-only scanned PDFs are not currently supported because the project does not perform OCR.

## Run the Streamlit application

```bash
python -m streamlit run streamlit_app.py
```

Open the local address displayed in the terminal, select **Index documents**, and then ask questions using the chat interface.

## Command-line usage

Ask a question:

```bash
python scripts/ask_documents.py \
    "What does the document say about the topic?"
```

Return more retrieved chunks:

```bash
python scripts/ask_documents.py \
    "What does the document say about the topic?" \
    --top-k 5
```

Inspect generated chunks:

```bash
python scripts/inspect_chunks.py
```

Run semantic search without answer generation:

```bash
python scripts/search_chunks.py \
    "Search question"
```

## Retrieval evaluation

Evaluation cases are stored in:

```text
data/evaluation/retrieval_cases.json
```

Each case contains:

- a natural-language question
- the expected source file
- a short exact phrase from the relevant passage

Run evaluation with:

```bash
python scripts/evaluate_retrieval.py --top-k 3
```

The script reports:

- **Hit rate at k:** whether the expected passage appeared within the top `k` results
- **Mean reciprocal rank:** how highly the expected passage was ranked

## Tests

Run the complete test suite:

```bash
pytest -v
```

The tests cover:

- document loading
- unsupported and empty files
- chunk construction and overlap
- invalid chunk settings
- similarity-based retrieval
- dimension validation
- context and prompt formatting
- generation behaviour using a fake API client
- empty questions, empty evidence and empty model responses

The fake client tests the generation integration without using API tokens or requiring network access.

GitHub Actions also runs the test suite automatically on pushes and pull requests to `main`.

## Design decisions

### Transparent retrieval implementation

The project performs vector similarity search directly with NumPy rather than initially relying on a vector database or RAG framework. This keeps the retrieval mechanics visible and testable.

### Source traceability

Each chunk retains its:

- source filename
- page number
- chunk identifier
- original word range

This metadata enables citations and makes retrieval failures easier to investigate.

### Separate query and document embeddings

Stored passages and questions are encoded separately using the embedding model's document and query interfaces.

### In-memory index

Embeddings are currently retained in memory by the `RAGAssistant` object. This is suitable for a small demonstration corpus but would not scale to a large production collection.

### Dependency injection

The answer generator accepts an optional API client. Tests inject a fake client, allowing request construction and failure behaviour to be checked without contacting an external service.

## Limitations

- The vector index is recreated whenever the application starts.
- Embeddings are stored only in memory.
- Chunking is word-based rather than structure-aware or semantic.
- Scanned PDFs requiring OCR are unsupported.
- Retrieval uses dense similarity without hybrid keyword search or reranking.
- The LLM is instructed to use citations, but citation correctness still requires evaluation.
- The application has no authentication or user-level document isolation.
- API use incurs external model costs.

## Potential future improvements

- Persistent vector storage using pgvector or a dedicated vector database
- Cached document embeddings
- Heading-, paragraph- or sentence-aware chunking
- Hybrid dense and keyword retrieval
- Cross-encoder reranking
- Automated answer faithfulness and citation evaluation
- Document upload through the interface
- Authentication and document access controls
- Containerisation and cloud deployment

These are deliberately outside the current MVP scope.

## Data and privacy

Documents placed in `data/raw` are excluded from version control by default.

Retrieved document text is supplied to the configured LLM API when a question is answered. Users should not process confidential or sensitive material without first reviewing the relevant security, privacy and data-retention requirements.

## Author

**Alexander Cowan**

- GitHub: [alexandercowan99](https://github.com/alexandercowan99)
- LinkedIn: [Alexander Cowan](https://www.linkedin.com/in/alexander-cowan-084960152/)