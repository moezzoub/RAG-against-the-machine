
from pathlib import Path

from .models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05


def calculate_iou(
    correct: MinimalSource,
    retrieved: MinimalSource,
) -> float:
    """Calculate the overlap ratio between two source ranges."""
    if correct.file_path != retrieved.file_path:
        return 0.0

    a_start = correct.first_character_index
    a_end = correct.last_character_index
    b_start = retrieved.first_character_index
    b_end = retrieved.last_character_index

    if not (0 <= a_start < a_end and 0 <= b_start < b_end):
        return 0.0

    intersection = max(0, min(a_end, b_end) - max(a_start, b_start))
    union = (a_end - a_start) + (b_end - b_start) - intersection

    return intersection / union


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    """Evaluate retrieval quality using average Recall@K and source IoU."""
    try:
        student = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_text(encoding="utf-8")
        )
        dataset = RagDataset.model_validate_json(
            Path(dataset_path).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as error:
        print("Evaluation error:", error)
        return

    if student.k <= 0:
        print("Invalid k in search results.")
        return

    ground_truth = {
        question.question_id: question.sources
        for question in dataset.rag_questions
        if isinstance(question, AnsweredQuestion) and question.sources
    }

    if not ground_truth:
        print("No ground-truth sources found.")
        return

    search_results = {
        result.question_id: result.retrieved_sources
        for result in student.search_results
    }

    print("Evaluation Results")
    print("==================")
    print("Ground-truth questions:", len(ground_truth))
    print("Retrieved questions:", len(search_results))

    for k in (1, 3, 5, 10):
        if k > student.k:
            continue

        total_recall = 0.0

        for question_id, correct_sources in ground_truth.items():
            retrieved = search_results.get(question_id, [])[:k]

            found = sum(
                any(
                    calculate_iou(correct, source) >= IOU_THRESHOLD
                    for source in retrieved
                )
                for correct in correct_sources
            )

            total_recall += found / len(correct_sources)

        average_recall = total_recall / len(ground_truth)
        print(f"Recall@{k}: {average_recall:.3f}")
