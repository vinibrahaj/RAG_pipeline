"""exercise indexing, ranking, generation and evaluation."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
from io import BytesIO

import pytest

from src.__main__ import Pipeline
from src.measurement import matches, recall
from src.models import MinimalSource, RagDataset, StudentSearchResults
from src.retrieval import build, chunks

PIPE = Pipeline()


@pytest.mark.parametrize("scope", ["docs", "code"])
def test_batch(tmp_path: Path, scope: str) -> None:
    """exercise batch search, recall, and both answer backends."""
    index = str(tmp_path / "index")
    PIPE.index(index_directory=index)
    inputs = f"data/datasets/UnansweredQuestions/{scope}.json"
    labels = f"data/datasets/AnsweredQuestions/{scope}.json"
    saved = PIPE.search_dataset(inputs, 5, str(tmp_path / "search"), index)
    scores = json.loads(PIPE.evaluate(saved, labels))
    assert scores["recall@1"] == 1
    answers = PIPE.answer_dataset(saved, str(tmp_path / "answers"), index, "extractive")
    rows = json.loads(Path(answers).read_text())["search_results"]
    for row, reference in zip(rows, json.loads(Path(labels).read_text())["rag_questions"]):
        assert reference["answer"] in row["answer"]
    response = BytesIO(b'{"message":{"content":"350 credits [1]"}}')
    with patch("src.generation.urlopen", return_value=response) as chat:
        result = PIPE.answer("home office", index_directory=index,
                             output_path=str(tmp_path / "answer"))
    payload = json.loads(chat.call_args.args[0].data)
    assert payload["model"] == "qwen3:0.6b"
    assert "350 credits" in payload["messages"][1]["content"]
    assert "350 credits [1]" in result


@pytest.mark.parametrize("suffix", [".md", ".py"])
def test_character_offsets(suffix: str) -> None:
    """preserve unicode and original newlines at tiny limits."""
    document = "# hé\r\n" + "π" * 50
    spans = list(chunks(document, suffix, 7))
    assert all(0 < b - a <= 7 for a, b in spans)
    assert "".join(document[a:b] for a, b in spans) == document


def test_measurement() -> None:
    """check threshold, file identity, partial recall and missing rows."""
    source = MinimalSource(file_path="a", first_character_index=0,
                           last_character_index=100)
    assert matches(source, source.model_copy(update={"last_character_index": 5}))
    assert not matches(source, source.model_copy(update={"last_character_index": 4}))
    other = source.model_copy(update={"file_path": "b"})
    labels = [{"question_id": q, "question": q, "answer": "x", "sources": [source, other]}
              for q in ["x", "y"]]
    dataset = RagDataset.model_validate({"rag_questions": labels})
    results = StudentSearchResults.model_validate({"k": 1, "search_results": [
        {"question_id": "x", "question": "x", "retrieved_sources": [source, source]}]})
    assert recall(results, dataset, 1) == 0.25
    assert recall(results, dataset, 0) == 0


def test_degenerate(tmp_path: Path) -> None:
    """check empty searches and failed index replacement."""
    raw = tmp_path / "raw"
    raw.mkdir()
    index = tmp_path / "index"
    (raw / "one.txt").write_text("equipment")
    build(raw, index, 20)
    (raw / "bad.md").write_bytes(b"\xff")
    with pytest.raises(UnicodeError):
        build(raw, index, 20)
    for question, k in [("", 5), ("unrelated", 5), ("equipment", 0)]:
        result = PIPE.search(question, k, str(index), str(tmp_path / "out"))
        assert json.loads(result)["search_results"][0]["retrieved_sources"] == []
    assert "one.txt" in PIPE.search("equipment", 1, str(index), str(tmp_path / "out"))
    malformed = tmp_path / "broken.json"
    malformed.write_text("{")
    for path in [malformed, tmp_path / "missing"]:
        proc = subprocess.run([sys.executable, "-m", "src", "search_dataset", str(path)],
                              capture_output=True, text=True)
        assert proc.returncode and "error:" in proc.stderr
        assert "Traceback" not in proc.stderr
