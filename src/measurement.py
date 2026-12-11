"""macro-average source recall for labeled questions."""

from .models import AnsweredQuestion, MinimalSource, RagDataset, StudentSearchResults


def matches(left: MinimalSource, right: MinimalSource) -> bool:
    """test exact path and at least five percent interval iou."""
    intersection = (min(left.last_character_index, right.last_character_index)
                    - max(left.first_character_index, right.first_character_index))
    union = (max(left.last_character_index, right.last_character_index)
             - min(left.first_character_index, right.first_character_index))
    return left.file_path == right.file_path and intersection * 20 >= union


def recall(results: StudentSearchResults, dataset: RagDataset, k: int) -> float:
    """count missing predictions as zero and reject ambiguous labels."""
    if not 0 <= k <= results.k:
        raise ValueError("k is outside the saved result depth")
    ranked = {row.question_id: row.retrieved_sources for row in results.search_results}
    if len(ranked) != len(results.search_results):
        raise ValueError("duplicate prediction id")
    scores: dict[str, float] = {}
    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion) or not question.sources:
            raise ValueError("each reference question needs labeled sources")
        if question.question_id in scores:
            raise ValueError("duplicate reference id")
        candidates = ranked.get(question.question_id, [])[:k]
        hits = sum(any(matches(label, candidate) for candidate in candidates)
                   for label in question.sources)
        scores[question.question_id] = hits / len(question.sources)
    if not scores:
        raise ValueError("reference dataset is empty")
    return sum(scores.values()) / len(scores)
