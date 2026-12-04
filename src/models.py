
from uuid import uuid4

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Represent a passage in a source file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent a question without an answer."""

    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent a question with its answer and reference sources."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Represent a collection of questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Represent the retrieved sources for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Represent search results with a generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Represent the retrieval results for multiple questions."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Represent retrieval results with generated answers."""

    search_results: list[MinimalAnswer]
    k: int
