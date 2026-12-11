"""validated pipeline records."""

from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self


class Record(BaseModel):
    """reject unexpected input fields."""

    model_config = ConfigDict(extra="forbid")


class MinimalSource(Record):
    """locate a half-open character range."""

    file_path: str = Field(min_length=1)
    first_character_index: int = Field(ge=0)
    last_character_index: int

    @model_validator(mode="after")
    def check_range(self) -> Self:
        """require a nonempty interval."""
        if self.last_character_index <= self.first_character_index:
            raise ValueError("source range must have positive length")
        return self


class UnansweredQuestion(Record):
    """identify a query."""

    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """store reference evidence and answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(Record):
    """group questions for batch processing."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(UnansweredQuestion):
    """keep evidence in rank order."""

    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """associate an answer with retrieved evidence."""

    answer: str


class StudentSearchResults(Record):
    """collect ranked results."""

    search_results: list[MinimalSearchResults]
    k: int = Field(ge=0)


class StudentSearchResultsAndAnswer(Record):
    """collect generated answers."""

    search_results: list[MinimalAnswer]
    k: int = Field(ge=0)
