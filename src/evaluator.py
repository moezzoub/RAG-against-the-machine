
from pathlib import Path

from .models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def calculate_iou(
    correct: MinimalSource,
    retrieved: MinimalSource,
) -> float:
    if correct.file_path != retrieved.file_path:
        return 0.0

    start = max(
        correct.first_character_index,
        retrieved.first_character_index,
    )

    end = min(
        correct.last_character_index,
        retrieved.last_character_index,
    )

    intersection = max(0, end - start)

    correct_length = (
        correct.last_character_index
        - correct.first_character_index
    )

    retrieved_length = (
        retrieved.last_character_index
        - retrieved.first_character_index
    )

    union = correct_length + retrieved_length - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
):
    try:
        student = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_text(
                encoding="utf-8"
            )
        )

        dataset = RagDataset.model_validate_json(
            Path(dataset_path).read_text(
                encoding="utf-8"
            )
        )

    except (OSError, ValueError) as error:
        print("Evaluation error:", error)
        return

    ground_truth = {}

    for question in dataset.rag_questions:
        if isinstance(question, AnsweredQuestion):
            if question.sources:
                ground_truth[question.question_id] = question.sources

    if not ground_truth:
        print("No ground-truth sources found.")
        return

    if student.k <= 0:
        print("Invalid k in search results.")
        return

    search_results = {}

    for result in student.search_results:
        search_results[result.question_id] = result.retrieved_sources

    print("Evaluation Results")
    print("==================")
    print("Ground-truth questions:", len(ground_truth))
    print("Retrieved questions:", len(search_results))

    for k in (1, 3, 5, 10):
        if k > student.k:
            continue

        total_recall = 0.0

        for question_id, correct_sources in ground_truth.items():
            retrieved_sources = search_results.get(
                question_id, []
            )[:k]

            found = 0

            for correct in correct_sources:
                for retrieved in retrieved_sources:
                    if calculate_iou(correct, retrieved) >= 0.05:
                        found += 1
                        break

            question_recall = found / len(correct_sources)
            total_recall += question_recall

        average_recall = total_recall / len(ground_truth)

        print(f"Recall@{k}: {average_recall:.3f}")
