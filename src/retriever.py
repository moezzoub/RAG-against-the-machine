
import json
import pickle
import re
from functools import lru_cache
from heapq import nlargest
from pathlib import Path
from typing import Any
from uuid import uuid4

from .models import (
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
)


BASE_DIR = Path(__file__).resolve().parent.parent


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def valid_query(query: str, k: int) -> bool:
    """Check whether the query and k are valid."""
    return (
        isinstance(query, str)
        and bool(query.strip())
        and isinstance(k, int)
        and k > 0
    )


@lru_cache(maxsize=1)
def load_index() -> tuple[Any, list[dict[str, Any]]]:
    """Load and cache the BM25 index and chunks."""
    directory = BASE_DIR / "data/processed"

    with (directory / "bm25.pkl").open("rb") as file:
        bm25 = pickle.load(file)

    chunks = json.loads(
        (directory / "chunks.json").read_text(encoding="utf-8")
    )

    if len(chunks) != bm25.corpus_size:
        raise ValueError("Index and chunks do not match.")

    return bm25, chunks


def retrieve(query: str, k: int = 5) -> list[dict[str, Any]]:
    """Retrieve the best chunks using BM25 and filename reranking."""
    if not valid_query(query, k):
        return []

    tokens = tokenize(query)

    if not tokens:
        return []

    bm25, chunks = load_index()
    scores = bm25.get_scores(tokens)

    if not any(scores):
        return []

    candidates = nlargest(
        max(200, k),
        range(len(scores)),
        key=lambda i: scores[i],
    )

    query_words = set(tokenize(
        re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", query)
    ))

    max_score = max(float(scores[candidates[0]]), 1.0)

    def rerank_score(i: int) -> float:
        filename = Path(chunks[i]["file_path"]).stem
        words = set(tokenize(filename))

        bonus = 0.07 * len(query_words & words)

        if words and words.issubset(query_words):
            bonus += 0.18

        return float(scores[i]) + bonus * max_score

    candidates.sort(key=rerank_score, reverse=True)

    return [chunks[i] for i in candidates[:k]]


def search(query: str, k: int = 5) -> None:
    """Search and print the results as validated JSON."""
    if not valid_query(query, k):
        print("Invalid question or k.")
        return

    try:
        sources = [
            MinimalSource.model_validate(chunk)
            for chunk in retrieve(query, k)
        ]

        result = MinimalSearchResults(
            question_id=str(uuid4()),
            question=query,
            retrieved_sources=sources,
        )

        output = StudentSearchResults(
            search_results=[result],
            k=k,
        )

        print(output.model_dump_json(indent=2))

    except (
        OSError, ValueError, KeyError, TypeError,
        EOFError, pickle.UnpicklingError,
    ) as error:
        print("Search error:", error)
