
from functools import lru_cache
from pathlib import Path

from ollama import chat
from tqdm import tqdm

from .models import (
    MinimalSource,
    MinimalAnswer,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MAX_CONTEXT_CHARS = 6000


@lru_cache(maxsize=64)
def read_source(file_path: str) -> str:
    """Read and cache a source file inside the project."""
    path = (BASE_DIR / file_path).resolve()

    if not path.is_relative_to(BASE_DIR):
        raise ValueError("Invalid source path.")

    return path.read_text(encoding="utf-8")


def build_context(sources: list[MinimalSource]) -> str:
    """Reconstruct context from valid sources within the size limit."""
    context = ""

    for source in sources:
        try:
            content = read_source(source.file_path)
        except (OSError, ValueError):
            continue

        start = source.first_character_index
        end = source.last_character_index

        if not 0 <= start < end <= len(content):
            continue

        part = f"Source: {source.file_path}\n{content[start:end]}"

        if context:
            part = "\n\n---\n\n" + part

        if len(context) + len(part) > MAX_CONTEXT_CHARS:
            break

        context += part

    return context


def answer_dataset(
    student_search_results_path: str,
    save_directory: str = "data/output/search_results_and_answer",
) -> None:
    """Generate answers for saved search results and export them as JSON."""
    try:
        input_path = Path(student_search_results_path)
        data = StudentSearchResults.model_validate_json(
            input_path.read_text(encoding="utf-8")
        )

        answers = []

        for item in tqdm(data.search_results, desc="Answering"):
            context = build_context(item.retrieved_sources)
            answer_text = "I don't know based on the available context."

            if item.question.strip() and context:
                prompt = f"""
Answer the question using only the provided context.
If the answer is not in the context, say you don't know.
Do not invent information.

Context:
{context}

Question:
{item.question}
"""
                try:
                    response = chat(
                        model="qwen3:0.6b",
                        messages=[{"role": "user", "content": prompt}],
                    )
                except Exception as error:
                    print("Ollama error:", error)
                    return

                answer_text = response.message.content or "I don't know."

            answers.append(
                MinimalAnswer(
                    question_id=item.question_id,
                    question=item.question,
                    retrieved_sources=item.retrieved_sources,
                    answer=answer_text,
                )
            )

        output = StudentSearchResultsAndAnswer(
            search_results=answers, k=data.k
        )

        output_path = Path(save_directory) / input_path.name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            output.model_dump_json(indent=2),
            encoding="utf-8",
        )

        print("Saved answers to:", output_path)

    except (OSError, ValueError, TypeError) as error:
        print("Answer dataset error:", error)
