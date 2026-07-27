from dataclasses import dataclass

from openai import OpenAI

from rag_assistant.retrieval import SearchResult


GENERATION_INSTRUCTIONS = """
You are a document question-answering assistant.

Answer the user's question using only the retrieved context provided.

Rules:
1. Do not use outside knowledge.
2. Cite supporting context using labels such as [S1] or [S2].
3. Do not invent source labels.
4. If the retrieved context does not contain enough information,
   clearly say that the available documents do not provide the answer.
5. Keep the answer direct and factual.
""".strip()


@dataclass(frozen=True)
class GeneratedAnswer:
    """An answer produced from retrieved document evidence."""

    text: str
    sources: tuple[SearchResult, ...]


def format_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks for inclusion in the model prompt."""

    formatted_sources: list[str] = []

    for source_number, result in enumerate(results, start=1):
        source_label = f"S{source_number}"

        page_label = (
            str(result.chunk.page_number)
            if result.chunk.page_number is not None
            else "Not applicable"
        )

        formatted_source = (
            f"[{source_label}]\n"
            f"Source: {result.chunk.source}\n"
            f"Page: {page_label}\n"
            f"Chunk ID: {result.chunk.chunk_id}\n"
            f"Content:\n{result.chunk.text}"
        )

        formatted_sources.append(formatted_source)

    return "\n\n".join(formatted_sources)


def build_generation_prompt(
    question: str,
    results: list[SearchResult],
) -> str:
    """Build the question and retrieved-context prompt."""

    context = format_context(results)

    return (
        f"Question:\n{question}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Write an answer supported by the retrieved context."
    )


class AnswerGenerator:
    """Generate answers grounded in retrieved document chunks."""

    def __init__(
        self,
        model_name: str,
        client: OpenAI | None = None,
    ) -> None:
        self.model_name = model_name
        self.client = client or OpenAI()

    def generate_answer(
        self,
        question: str,
        results: list[SearchResult],
    ) -> GeneratedAnswer:
        """Generate a cited answer from retrieved search results."""

        cleaned_question = question.strip()

        if not cleaned_question:
            raise ValueError("question cannot be empty")

        if not results:
            return GeneratedAnswer(
                text=(
                    "I could not find any relevant information in "
                    "the available documents."
                ),
                sources=(),
            )

        prompt = build_generation_prompt(
            question=cleaned_question,
            results=results,
        )

        response = self.client.responses.create(
            model=self.model_name,
            instructions=GENERATION_INSTRUCTIONS,
            input=prompt,
        )

        answer_text = response.output_text.strip()

        if not answer_text:
            raise RuntimeError("The language model returned an empty answer")

        return GeneratedAnswer(
            text=answer_text,
            sources=tuple(results),
        )