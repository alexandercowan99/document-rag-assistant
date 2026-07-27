import os
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

DOCUMENT_DIRECTORY = Path("data/raw")
DEFAULT_TOP_K = 3

def initialise_session_state() -> None:
    """Create the session values used by the application."""

    if "assistant" not in st.session_state:
        st.session_state.assistant = None

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "index_summary" not in st.session_state:
        st.session_state.index_summary = None

def serialise_sources(generated_answer: Any) -> list[dict[str, Any]]:
    """Convert retrieved source objects into display-friendly dictionaries."""

    sources: list[dict[str, Any]] = []

    for source_number, result in enumerate(
        generated_answer.sources,
        start=1,
    ):
        sources.append(
            {
                "label": f"S{source_number}",
                "source": result.chunk.source,
                "page": result.chunk.page_number,
                "score": result.score,
                "chunk_id": result.chunk.chunk_id,
            }
        )

    return sources


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Display the evidence associated with an answer."""

    if not sources:
        return

    with st.expander("Retrieved sources"):
        for source in sources:
            page_label = (
                source["page"]
                if source["page"] is not None
                else "N/A"
            )

            st.markdown(
                f"**[{source['label']}]** "
                f"`{source['source']}` — page {page_label}"
            )

            st.caption(
                f"Similarity: {source['score']:.4f} | "
                f"Chunk ID: {source['chunk_id']}"
            )


load_dotenv()

st.set_page_config(
    page_title="Document RAG Assistant",
    page_icon="📚",
    layout="centered",
)

initialise_session_state()

st.title("📚 Document RAG Assistant")

st.write(
    "Ask questions about the documents stored in `data/raw`. "
    "Answers are generated using retrieved source evidence."
)

with st.sidebar:
    st.header("Document index")

    st.caption(f"Document directory: `{DOCUMENT_DIRECTORY}`")

    top_k = st.number_input(
        "Chunks retrieved per question",
        min_value=1,
        max_value=10,
        value=DEFAULT_TOP_K,
        step=1,
    )

    index_clicked = st.button(
        "Index documents",
        type="primary",
        use_container_width=True,
    )

    clear_clicked = st.button(
        "Clear conversation",
        use_container_width=True,
    )

    if clear_clicked:
        st.session_state.messages = []

    if index_clicked:
        from rag_assistant.pipeline import RAGAssistant

        api_key = os.getenv("OPENAI_API_KEY")
        model_name = os.getenv("OPENAI_MODEL")

        if not api_key:
            st.error(
                "OPENAI_API_KEY is missing from the local .env file."
            )

        elif not model_name:
            st.error(
                "OPENAI_MODEL is missing from the local .env file."
            )

        else:
            try:
                assistant = RAGAssistant(
                    document_directory=DOCUMENT_DIRECTORY,
                    model_name=model_name,
                    top_k=int(top_k),
                )

                with st.spinner(
                    "Loading, chunking and embedding documents..."
                ):
                    document_count, chunk_count = (
                        assistant.index_documents()
                    )

                st.session_state.assistant = assistant
                st.session_state.messages = []
                st.session_state.index_summary = (
                    f"Indexed {document_count} document units "
                    f"and {chunk_count} chunks."
                )

                st.success(st.session_state.index_summary)

            except Exception as error:
                st.session_state.assistant = None
                st.session_state.index_summary = None

                st.error(f"Indexing failed: {error}")

    if st.session_state.index_summary:
        st.info(st.session_state.index_summary)


if st.session_state.assistant is None:
    st.info(
        "Select **Index documents** in the sidebar before "
        "asking a question."
    )


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources", []))


question = st.chat_input(
    "Ask a question about your documents",
    disabled=st.session_state.assistant is None,
)


if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner(
                "Retrieving evidence and generating an answer..."
            ):
                generated_answer = (
                    st.session_state.assistant.ask(question)
                )

            st.markdown(generated_answer.text)

            sources = serialise_sources(generated_answer)
            render_sources(sources)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": generated_answer.text,
                    "sources": sources,
                }
            )

        except Exception as error:
            st.error(f"Unable to answer the question: {error}")