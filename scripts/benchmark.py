"""measure demo retrieval at two chunk sizes."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.__main__ import ranked
from src.measurement import recall
from src.models import RagDataset, StudentSearchResults
from src.retrieval import Retriever, build


def benchmark() -> None:
    """time indexing and 200 searches, then score each labeled set."""
    labels = {path.stem: RagDataset.model_validate_json(path.read_bytes())
              for path in sorted(Path("data/datasets/AnsweredQuestions").glob("*.json"))}
    questions = [q for dataset in labels.values() for q in dataset.rag_questions]
    with TemporaryDirectory() as directory:
        index = Path(directory)
        for limit in (64, 2000):
            started = perf_counter()
            count = build(Path("data/raw"), index, limit)
            print(f"{limit=} chunks={count} index={perf_counter() - started:.4f}s")
            with closing(Retriever(index)) as retriever:
                started = perf_counter()
                for i in range(200):
                    retriever.search(questions[i % len(questions)].question, 5)
                print(f"200 searches={perf_counter() - started:.4f}s")
                for name, dataset in labels.items():
                    rows = [ranked(retriever, q, 5) for q in dataset.rag_questions]
                    results = StudentSearchResults(search_results=rows, k=5)
                    print(name, {k: recall(results, dataset, k) for k in (1, 3, 5)})


if __name__ == "__main__":
    benchmark()
