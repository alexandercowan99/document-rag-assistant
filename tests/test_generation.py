from rag_assistant.chunking import TextChunk
import pytest

from rag_assistant.generation import (
    AnswerGenerator,
    GENERATION_INSTRUCTIONS,
    build_generation_prompt,
    format_context,
)
from rag_assistant.retrieval import SearchResult

class FakeResponse:
    """A predictable replacement for an OpenAI response."""

    def __init__(self, output_text: str) -> None:
        self.output_text = output_text


class FakeResponsesAPI:
    """A fake version of client.responses."""

    def __init__(self, output_text: str) -> None:
        self.output_text = output_text
        self.last_request: dict[str, str] | None = None

    def create(
        self,
        *,
        model: str,
        instructions: str,
        input: str,
    ) -> FakeResponse:
        self.last_request = {
            "model": model,
            "instructions": instructions,
            "input": input,
        }

        return FakeResponse(output_text=self.output_text)


class FakeOpenAIClient:
    """A fake client exposing a responses API."""

    def __init__(self, output_text: str) -> None:
        self.responses = FakeResponsesAPI(
            output_text=output_text,
        )

def create_search_result(
    chunk_id: str,
    source: str,
    text: str,
    page_number: int | None,
    score: float,
) -> SearchResult:
    chunk = TextChunk(
        chunk_id=chunk_id,
        source=source,
        text=text,
        page_number=page_number,
        start_word=0,
        end_word=10,
    )

    return SearchResult(
        chunk=chunk,
        score=score,
    )


def test_format_context_adds_numbered_source_labels() -> None:
    results = [
        create_search_result(
            chunk_id="report.pdf::page-2::chunk-0",
            source="report.pdf",
            text="Tigers are large cats.",
            page_number=2,
            score=0.85,
        ),
        create_search_result(
            chunk_id="report.pdf::page-3::chunk-0",
            source="report.pdf",
            text="Lions live in social groups.",
            page_number=3,
            score=0.72,
        ),
    ]

    context = format_context(results)

    assert "[S1]" in context
    assert "[S2]" in context
    assert "Source: report.pdf" in context
    assert "Page: 2" in context
    assert "Tigers are large cats." in context


def test_format_context_handles_missing_page_number() -> None:
    results = [
        create_search_result(
            chunk_id="notes.txt::no-page::chunk-0",
            source="notes.txt",
            text="Some useful notes.",
            page_number=None,
            score=0.80,
        )
    ]

    context = format_context(results)

    assert "Page: Not applicable" in context


def test_build_generation_prompt_contains_question_and_context() -> None:
    results = [
        create_search_result(
            chunk_id="report.pdf::page-2::chunk-0",
            source="report.pdf",
            text="Tigers are large cats.",
            page_number=2,
            score=0.85,
        )
    ]

    prompt = build_generation_prompt(
        question="What does the document say about tigers?",
        results=results,
    )

    assert "What does the document say about tigers?" in prompt
    assert "Tigers are large cats." in prompt
    assert "[S1]" in prompt

def test_generate_answer_uses_client_and_preserves_sources() -> None:
    result = create_search_result(
        chunk_id="report.pdf::page-2::chunk-0",
        source="report.pdf",
        text="Tigers are the largest living cat species.",
        page_number=2,
        score=0.91,
    )

    fake_client = FakeOpenAIClient(
        output_text=(
            "Tigers are described as the largest "
            "living cat species [S1]."
        )
    )

    generator = AnswerGenerator(
        model_name="test-model",
        client=fake_client,
    )

    answer = generator.generate_answer(
        question="What does the document say about tigers?",
        results=[result],
    )

    assert answer.text == (
        "Tigers are described as the largest "
        "living cat species [S1]."
    )

    assert answer.sources == (result,)

    assert fake_client.responses.last_request is not None

    assert (
        fake_client.responses.last_request["model"]
        == "test-model"
    )

    assert (
        fake_client.responses.last_request["instructions"]
        == GENERATION_INSTRUCTIONS
    )

    assert (
        "What does the document say about tigers?"
        in fake_client.responses.last_request["input"]
    )

    assert (
        "Tigers are the largest living cat species."
        in fake_client.responses.last_request["input"]
    )

def test_generate_answer_without_results_skips_client() -> None:
    fake_client = FakeOpenAIClient(
        output_text="This should never be returned."
    )

    generator = AnswerGenerator(
        model_name="test-model",
        client=fake_client,
    )

    answer = generator.generate_answer(
        question="What is the answer?",
        results=[],
    )

    assert answer.text == (
        "I could not find any relevant information in "
        "the available documents."
    )

    assert answer.sources == ()
    assert fake_client.responses.last_request is None

def test_generate_answer_rejects_empty_question() -> None:
    result = create_search_result(
        chunk_id="report.pdf::page-2::chunk-0",
        source="report.pdf",
        text="Tigers are large cats.",
        page_number=2,
        score=0.91,
    )

    fake_client = FakeOpenAIClient(
        output_text="Some answer"
    )

    generator = AnswerGenerator(
        model_name="test-model",
        client=fake_client,
    )

    with pytest.raises(
        ValueError,
        match="question cannot be empty",
    ):
        generator.generate_answer(
            question="   ",
            results=[result],
        )

    assert fake_client.responses.last_request is None

def test_generate_answer_rejects_empty_model_output() -> None:
    result = create_search_result(
        chunk_id="report.pdf::page-2::chunk-0",
        source="report.pdf",
        text="Tigers are large cats.",
        page_number=2,
        score=0.91,
    )

    fake_client = FakeOpenAIClient(
        output_text="   "
    )

    generator = AnswerGenerator(
        model_name="test-model",
        client=fake_client,
    )

    with pytest.raises(
        RuntimeError,
        match="language model returned an empty answer",
    ):
        generator.generate_answer(
            question="What are tigers?",
            results=[result],
        )