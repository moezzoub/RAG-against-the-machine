
from functools import lru_cache
from pathlib import Path

from ollama import chat
from tqdm import tqdm

from .models import (
    MinimalAnswer,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


BASE_DIR = Path(__file__).resolve().parent.parent

MAX_CONTEXT_CHARS = 6000


@lru_cache(maxsize=64)
def read_source(file_path: str) -> str:
    path = (BASE_DIR / file_path).resolve()

    if not path.is_relative_to(BASE_DIR):
        raise ValueError("Invalid source path.")

    return path.read_text(encoding="utf-8")


def answer_dataset(
    student_search_results_path: str,
    save_directory: str = "data/output/search_results_and_answer",
):
    input_path = Path(student_search_results_path)

    try:
        data = StudentSearchResults.model_validate_json(
            input_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as error:
        print("Input error:", error)
        return

    answers = []

    for item in tqdm(data.search_results, desc="Answering"):
        context_parts = []
        context_length = 0

        for source in item.retrieved_sources:
            try:
                content = read_source(source.file_path)
            except (OSError, UnicodeError, ValueError):
                continue

            start = source.first_character_index
            end = source.last_character_index

            if not (0 <= start < end <= len(content)):
                continue

            snippet = content[start:end]

            part = (
                f"Source: {source.file_path}\n"
                f"{snippet}"
            )

            if context_length + len(part) > MAX_CONTEXT_CHARS:
                break

            context_parts.append(part)
            context_length += len(part)

        if not item.question.strip() or not context_parts:
            answer_text = (
                "I don't know based on the available context."
            )
        else:
            context = "\n\n---\n\n".join(context_parts)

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
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                )
            except Exception as error:
                print("Ollama error:", error)
                return

            answer_text = (
                response.message.content or "I don't know."
            )

        result = MinimalAnswer(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=item.retrieved_sources,
            answer=answer_text,
        )

        answers.append(result)

    output = StudentSearchResultsAndAnswer(
        search_results=answers,
        k=data.k,
    )

    output_path = Path(save_directory) / input_path.name

    try:
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            output.model_dump_json(indent=2),
            encoding="utf-8",
        )
    except OSError as error:
        print("Save error:", error)
        return

    print("Saved answers to:", output_path)
