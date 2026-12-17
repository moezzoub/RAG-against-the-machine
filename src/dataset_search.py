
import pickle
from pathlib import Path

from tqdm import tqdm

from .models import (
    RagDataset,
    MinimalSource,
    MinimalSearchResults,
    StudentSearchResults,
)
from .retriever import retrieve


def search_dataset(
    dataset_path: str,
    k: int = 10,
    save_directory: str = "data/output/search_results",
) -> None:
    """Retrieve relevant sources for every question and save JSON results."""
    if type(k) is not int or k <= 0:
        print("Invalid k.")
        return

    try:
        input_path = Path(dataset_path)
        dataset = RagDataset.model_validate_json(
            input_path.read_text(encoding="utf-8")
        )

        results = []

        for question in tqdm(dataset.rag_questions, desc="Searching"):
            chunks = retrieve(question.question, k)
            sources = [
                MinimalSource.model_validate(chunk)
                for chunk in chunks
            ]

            results.append(
                MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=sources,
                )
            )

        output = StudentSearchResults(search_results=results, k=k)

        output_path = Path(save_directory) / input_path.name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            output.model_dump_json(indent=2),
            encoding="utf-8",
        )

        print("Saved results to:", output_path)

    except (
        OSError, ValueError, KeyError, TypeError,
        EOFError, pickle.UnpicklingError,
    ) as error:
        print("Search dataset error:", error)
