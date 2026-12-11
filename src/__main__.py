"""command line entry points for the policy rag pipeline."""

import json
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import fire
from pydantic import BaseModel
from tqdm import tqdm

from .generation import generate
from .measurement import recall
from .models import (MinimalSearchResults, RagDataset, StudentSearchResults,
                     StudentSearchResultsAndAnswer, UnansweredQuestion)
from .retrieval import Retriever, build

INDEX = "data/processed"
MODEL = "qwen3:0.6b"
ENDPOINT = "http://localhost:11434"


def save(record: BaseModel, destination: Path) -> str:
    """atomically publish validated json."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return str(destination)


def ranked(retriever: Retriever, question: UnansweredQuestion,
           k: int) -> MinimalSearchResults:
    """preserve question identity while searching."""
    return MinimalSearchResults(question_id=question.question_id,
                                question=question.question,
                                retrieved_sources=retriever.search(question.question, k))


class Pipeline:
    """index, search, answer, and measure retrieval."""

    def index(self, max_chunk_size: int = 2000, raw_directory: str = "data/raw",
              index_directory: str = INDEX) -> str:
        """build the persistent passage index."""
        count = build(Path(raw_directory), Path(index_directory), max_chunk_size)
        return f"indexed {count} passages"

    def search(self, query: str, k: int = 5, index_directory: str = INDEX,
               output_path: str = "data/output/search.json") -> str:
        """save and display one ranked search."""
        with closing(Retriever(Path(index_directory))) as retriever:
            row = ranked(retriever, UnansweredQuestion(question=query), k)
        result = StudentSearchResults(search_results=[row], k=k)
        save(result, Path(output_path))
        return result.model_dump_json(indent=2)

    def answer(self, query: str, k: int = 5, index_directory: str = INDEX,
               model: str = MODEL, endpoint: str = ENDPOINT,
               output_path: str = "data/output/answer.json") -> str:
        """retrieve and answer one question."""
        with closing(Retriever(Path(index_directory))) as retriever:
            row = ranked(retriever, UnansweredQuestion(question=query), k)
            answer = generate(row, retriever, model, endpoint)
        result = StudentSearchResultsAndAnswer(search_results=[answer], k=k)
        save(result, Path(output_path))
        return result.model_dump_json(indent=2)

    def search_dataset(self, dataset_path: str, k: int = 5,
                       save_directory: str = "data/output/search_results",
                       index_directory: str = INDEX) -> str:
        """save ranked passages for every input question."""
        source = Path(dataset_path)
        dataset = RagDataset.model_validate_json(source.read_bytes())
        with closing(Retriever(Path(index_directory))) as retriever:
            rows = [ranked(retriever, question, k)
                    for question in tqdm(dataset.rag_questions, desc="retrieving")]
        return save(StudentSearchResults(search_results=rows, k=k),
                    Path(save_directory) / source.name)

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str = "data/output/search_results_and_answer",
                       index_directory: str = INDEX, model: str = MODEL,
                       endpoint: str = ENDPOINT) -> str:
        """answer from previously ranked evidence."""
        source = Path(student_search_results_path)
        results = StudentSearchResults.model_validate_json(source.read_bytes())
        with closing(Retriever(Path(index_directory))) as retriever:
            answers = [generate(row, retriever, model, endpoint)
                       for row in tqdm(results.search_results, desc="answering")]
        return save(StudentSearchResultsAndAnswer(search_results=answers, k=results.k),
                    Path(save_directory) / source.name)

    def evaluate(self, student_search_results_path: str, dataset_path: str,
                 k: int | None = None) -> str:
        """report macro recall at the requested cutoffs."""
        results = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_bytes())
        dataset = RagDataset.model_validate_json(Path(dataset_path).read_bytes())
        depths = ([k] if k is not None else
                  sorted({n for n in (1, 3, 5, results.k) if n <= results.k}))
        return json.dumps({f"recall@{n}": recall(results, dataset, n) for n in depths})


if __name__ == "__main__":
    try:
        fire.Fire(Pipeline())
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error, OverflowError) as e:
        sys.exit(f"error: {e}")
