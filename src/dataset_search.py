
from pathlib import Path

from pydantic import ValidationError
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
):
    if not isinstance(k, int) or k <= 0:
        print("Invalid k.")
        return

    input_path = Path(dataset_path)

    # Load and validate dataset
    try:
        dataset = RagDataset.model_validate_json(
            input_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError, ValidationError) as error:
        print("Dataset error:", error)
        return

    results = []

    # Search every question
    try:
        for question in tqdm(
            dataset.rag_questions,
            desc="Searching",
        ):
            if question.question.strip():
                chunks = retrieve(question.question, k)
            else:
                chunks = []

            sources = []

            for chunk in chunks:
                source = MinimalSource(
                    file_path=chunk["file_path"],
                    first_character_index=(
                        chunk["first_character_index"]
                    ),
                    last_character_index=(
                        chunk["last_character_index"]
                    ),
                )

                sources.append(source)

            result = MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources,
            )

            results.append(result)

        # Validate final output
        output = StudentSearchResults(
            search_results=results,
            k=k,
        )

        # Save JSON
        output_dir = Path(save_directory)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / input_path.name

        output_path.write_text(
            output.model_dump_json(indent=2),
            encoding="utf-8",
        )

    except (OSError, ValueError, KeyError, TypeError) as error:
        print("Search dataset error:", error)
        return

    print("Saved results to:", output_path)
