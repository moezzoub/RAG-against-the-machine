
import subprocess
import sys
from pathlib import Path

import fire

from .retriever import search
from .answerer import answer
from .dataset_search import search_dataset
from .dataset_answer import answer_dataset
from .evaluator import evaluate

BASE_DIR = Path(__file__).resolve().parent.parent


def index(max_chunk_size: int = 2000) -> None:
    """Create document chunks and build the BM25 index."""
    if type(max_chunk_size) is not int:
        print("max_chunk_size must be an integer.")
        return

    if not 1 <= max_chunk_size <= 2000:
        print("max_chunk_size must be between 1 and 2000.")
        return

    try:
        print("Step 1: Creating chunks...", flush=True)
        subprocess.run(
            [
                sys.executable, "src/indexer.py",
                "--max_chunk_size", str(max_chunk_size),
            ],
            cwd=BASE_DIR,
            check=True,
        )

        print("Step 2: Building BM25 index...", flush=True)
        subprocess.run(
            [sys.executable, "src/bm25_index.py"],
            cwd=BASE_DIR,
            check=True,
        )

    except (OSError, subprocess.CalledProcessError) as error:
        print("Indexing failed:", error)
        return

    print("Indexing complete!")


if __name__ == "__main__":
    fire.Fire({
        "index": index,
        "search": search,
        "answer": answer,
        "search_dataset": search_dataset,
        "answer_dataset": answer_dataset,
        "evaluate": evaluate,
    })
