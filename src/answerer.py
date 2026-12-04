
import json
import pickle
from uuid import uuid4

from ollama import chat

from .models import (
    MinimalSource,
    MinimalAnswer,
    StudentSearchResultsAndAnswer,
)
from .retriever import retrieve


def answer(query: str, k: int = 5):
    if not query.strip() or k <= 0:
        print("Invalid question or k.")
        return

    try:
        chunks = retrieve(query, k)
    except (
        OSError,
        ValueError,
        json.JSONDecodeError,
        pickle.UnpicklingError,
    ) as error:
        print("Retrieval error:", error)
        return

    sources = []

    for chunk in chunks:
        source = MinimalSource(
            file_path=chunk["file_path"],
            first_character_index=chunk["first_character_index"],
            last_character_index=chunk["last_character_index"],
        )
        sources.append(source)

    context_parts = []

    for chunk in chunks:
        context_parts.append(
            f"Source: {chunk['file_path']}\n"
            f"{chunk['text']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""
Answer the question using only the provided context.
If the context does not contain the answer, say you don't know.
Do not invent information.

Context:
{context}

Question:
{query}
"""

    if not chunks:
        answer_text = "I don't know based on the available context."
    else:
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

        answer_text = response.message.content or "I don't know."

    result = MinimalAnswer(
        question_id=str(uuid4()),
        question=query,
        retrieved_sources=sources,
        answer=answer_text,
    )

    output = StudentSearchResultsAndAnswer(
        search_results=[result],
        k=k,
    )

    print(output.model_dump_json(indent=2))
