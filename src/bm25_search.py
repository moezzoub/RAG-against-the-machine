
import pickle
from uuid import uuid4

from ollama import chat

from .models import (
    MinimalSource,
    MinimalAnswer,
    StudentSearchResultsAndAnswer,
)
from .retriever import retrieve, valid_query


def answer(query: str, k: int = 5) -> None:
    """Retrieve relevant context and generate an answer with Qwen."""
    if not valid_query(query, k):
        print("Invalid question or k.")
        return

    try:
        chunks = retrieve(query, k)

        sources = [
            MinimalSource.model_validate(chunk)
            for chunk in chunks
        ]

        context = "\n\n---\n\n".join(
            f"Source: {chunk['file_path']}\n{chunk['text']}"
            for chunk in chunks
        )

    except (
        OSError, ValueError, KeyError, TypeError,
        EOFError, pickle.UnpicklingError,
    ) as error:
        print("Retrieval error:", error)
        return

    answer_text = "I don't know based on the available context."

    if chunks:
        prompt = f"""
Answer the question using only the provided context.
If the context does not contain the answer, say you don't know.
Do not invent information.

Context:
{context}

Question:
{query}
"""

        try:
            response = chat(
                model="qwen3:0.6b",
                messages=[{"role": "user", "content": prompt}],
            )
            answer_text = response.message.content or "I don't know."

        except Exception as error:
            print("Ollama error:", error)
            return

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
