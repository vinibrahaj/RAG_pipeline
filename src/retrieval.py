"""persistent bm25 retrieval using sqlite fts5."""

import ast
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from typing import Iterator

from tqdm import tqdm

from .models import MinimalSource

STOP = set("a an the is are do does i to for and of in what how can my".split())


def chunks(document: str, suffix: str, limit: int) -> Iterator[tuple[int, int]]:
    """split at definitions or markdown sections and bound long sections."""
    if not 1 <= limit <= 2000:
        raise ValueError("max_chunk_size must be between 1 and 2000")
    boundaries = {0, len(document)}
    if suffix == ".py":
        try:
            offsets = [0] + [match.end() for match in re.finditer("\n", document)]
            for node in ast.walk(ast.parse(document)):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)):
                    first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                    boundaries.add(offsets[first - 1])
        except (SyntaxError, ValueError):
            pass
    else:
        boundaries.update(m.start() for m in re.finditer(r"(?m)^#{1,6}\s", document))
    for start, end in pairwise(sorted(boundaries)):
        while start < end:
            stop = min(start + limit, end)
            if stop < end:
                newline = document.rfind("\n", start, stop)
                if newline >= start:
                    stop = newline + 1
            if document[start:stop].strip():
                yield start, stop
            start = stop


def terms(text: str) -> list[str]:
    """split compound identifiers and normalize query terms."""
    expanded = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return re.findall(r"[^\W_]+", expanded.casefold())


def build(raw: Path, directory: Path, limit: int) -> int:
    """publish a complete index after successful ingestion."""
    if not raw.is_dir() or not 1 <= limit <= 2000:
        raise ValueError("provide a corpus directory and chunk size from 1 to 2000")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temporary:
        path = Path(temporary.name)
    count = 0
    try:
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE VIRTUAL TABLE chunks USING fts5("
                       "words, title, path UNINDEXED, start UNINDEXED, "
                       "stop UNINDEXED, body UNINDEXED, tokenize='porter unicode61')")
            db.execute("CREATE TABLE locations(path TEXT, start INTEGER, stop INTEGER, "
                       "chunk_id INTEGER, PRIMARY KEY(path,start,stop)) WITHOUT ROWID")
            for file in tqdm(sorted(raw.rglob("*")), desc="indexing"):
                if file.suffix.lower() not in {".py", ".md", ".txt", ".rst"}:
                    continue
                if not file.is_file() or file.is_symlink():
                    continue
                document = file.read_bytes().decode("utf-8")
                name = os.path.relpath(file)
                for start, stop in chunks(document, file.suffix.lower(), limit):
                    body = document[start:stop]
                    db.execute("INSERT INTO chunks VALUES(?,?,?,?,?,?)",
                               (" ".join(terms(body)), " ".join(terms(file.stem)),
                                name, start, stop, body))
                    db.execute("INSERT INTO locations VALUES(?,?,?,last_insert_rowid())",
                               (name, start, stop))
                    count += 1
            db.commit()
        path.replace(directory / "index.sqlite")
    finally:
        path.unlink(missing_ok=True)
    return count


class Retriever:
    """query one read-only index snapshot."""

    def __init__(self, directory: Path) -> None:
        """open an existing index."""
        uri = (directory / "index.sqlite").resolve().as_uri()
        self.db = sqlite3.connect(uri + "?mode=ro", uri=True)
        self.db.execute("BEGIN")

    def close(self) -> None:
        """release the snapshot."""
        self.db.close()

    def search(self, question: str, k: int) -> list[MinimalSource]:
        """rank matching passages by bm25."""
        if k < 0:
            raise ValueError("k must be nonnegative")
        words = sorted(set(terms(question)) - STOP)
        if not words or not k:
            return []
        query = " OR ".join(f'"{word}"' for word in words)
        rows = self.db.execute("SELECT path,start,stop FROM chunks "
                               "WHERE chunks MATCH ? ORDER BY rank,rowid LIMIT ?",
                               (query, k))
        return [MinimalSource(file_path=p, first_character_index=a,
                              last_character_index=b) for p, a, b in rows]

    def passage(self, source: MinimalSource) -> str:
        """resolve evidence against the saved corpus snapshot."""
        location = (source.file_path, source.first_character_index,
                    source.last_character_index)
        row = self.db.execute(
            "SELECT body FROM chunks WHERE rowid=(SELECT chunk_id FROM locations "
            "WHERE path=? AND start=? AND stop=?)", location).fetchone()
        if row is None:
            raise ValueError("source missing from index; rerun search_dataset")
        return str(row[0])
