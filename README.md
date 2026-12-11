## Description

This Python RAG pipeline answers questions about a fictional company's work policies. The demo pairs a handbook with Python benefit rules so you can inspect retrieval quality for prose and code separately. A question about equipment expenses should lead to the home office section and its 350-credit annual allowance.

## Instructions

Use Python 3.10 or later with SQLite FTS5, and install uv. Run these commands from the repository root. The first sync installs the locked Python dependencies.

```sh
uv sync --locked
uv run python -m src index
uv run python -m src search "How much is the home office allowance?" --k 3
uv run python -m src answer "How much is the home office allowance?" --model extractive
```

Extractive mode quotes the highest-ranked passage and runs offline after installation. For generated answers, install Ollama, start its local service with `ollama serve` if needed, then run the following. The pull downloads the quantized Qwen3-0.6B weights once.

```sh
ollama pull qwen3:0.6b
uv run python -m src answer "How much can I expense for home office equipment?"
```

The model endpoint defaults to localhost port 11434. Override it with `--endpoint`. Inspect the returned JSON to check the answer against its source spans. Single-query commands also save JSON and accept `--output_path`.

## Testing the complete pipeline

```sh
make test
make lint
uv run python -m scripts.benchmark

scope=UnansweredQuestions
name=docs.json
results=data/output/search_results/$scope
answers=data/output/search_results_and_answer/$scope
uv run python -m src index --max_chunk_size 2000
uv run python -m src search_dataset --dataset_path data/datasets/$scope/$name --k 5 --save_directory "$results"
uv run python -m src evaluate --student_search_results_path "$results/$name" --dataset_path data/datasets/AnsweredQuestions/$name
uv run python -m src answer_dataset --student_search_results_path "$results/$name" --save_directory "$answers" --model extractive
```

Repeat with `name=code.json` for the benefits functions. Remove `--model extractive` to run the batch through Ollama. For a live generation smoke test, verify that the allowance answer says 350 credits per calendar year, cites a passage, and agrees with the text at that location. Automated tests use a simulated chat response so they can run without weights. They also check actual ranked passages, character bounds, malformed inputs, failed rebuilds and partial recall.

To test another corpus, pass `--raw_directory` and `--index_directory` to index, then pass the same index directory to the search and answer commands. Rebuild and rerun search after editing the corpus. For batch measurement, supply matching question IDs in the query and reference files. Copy the format in `data/datasets/`. Source paths are relative to the project root. Use distinct output directories for datasets with the same filename.

## Architecture and design

1. The indexer reads UTF-8 Python, Markdown, text and reStructuredText files. It decodes original bytes to preserve CRLF offsets. Character spans use Python slicing conventions with an exclusive end.
2. The Python chunker starts sections at classes and functions, including decorators. If parsing fails it uses bounded text windows. The prose chunker starts sections at Markdown headings. Both split oversized sections at newlines when possible and hard-split long lines. The maximum is 2,000 characters.
3. SQLite FTS5 stores searchable passage and filename terms alongside original text. Preprocessing splits camel case and underscores. The Porter tokenizer handles common English inflections. BM25 ranks passages matching any remaining query term. Tied passages retain insertion order. SQLite publishes the finished index by atomic replacement so a failed rebuild preserves the last working index.
4. The answer stage resolves stored ranges against indexed text. It supplies numbered passages in rank order, reserves space for the question and answer using a conservative UTF-8 byte budget, and asks Qwen to cite evidence or abstain. Empty retrieval produces an explicit insufficient-evidence response. Lexical overlap can still be incidental, so check the cited text.
5. The measurement tool compares source paths exactly and accepts character intervals with intersection-over-union of at least 0.05. It averages the fraction of reference spans found per question. Missing predictions contribute zero. Answer wording does not affect this score.

## Performance on the demo

Measured with six handbook questions and two code questions. Timings cover indexing and 200 repeated searches against an open index, excluding CLI startup and model generation.

| Chunk limit | Passages | Index time | 200 searches | Docs recall@1 / @5 | Code recall@1 / @5 |
|---:|---:|---:|---:|---:|---:|
| 64 | 26 | 0.028 s | 0.009 s | 0.50 / 0.83 | 0.00 / 0.00 |
| 2000 | 9 | 0.007 s | 0.008 s | 1.00 / 1.00 | 1.00 / 1.00 |

The 64-character limit splits function identifiers away from the return statements used as reference evidence. The default keeps these short functions together. These figures describe the bundled demo. The official vLLM corpus and reference questions were unavailable for benchmarking.

## Resources

- [SQLite FTS5 and BM25](https://www.sqlite.org/fts5.html)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Ollama chat API](https://docs.ollama.com/api/chat)
- [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

Codex helped on the research of the assignment, creating tests and best implementation practices for a RAG pipeline.
