# Final Test Report

Date: 2026-12-10

## Summary

The project now has a documented five-agent workflow, persistent full-corpus semantic embeddings, content-verified judgment handling, four retrieval metrics, citation-grounded extractive answers, input/cache reliability checks, six-section Streamlit AppTest coverage, and a README. This report distinguishes tests run from remaining limits; it does not declare broad retrieval quality proven because only one query has complete judgments.

## Tests executed

### Automated tests

Command:

```powershell
python -B -m unittest discover -v
```

Result: **23 tests passed, 0 failed, in 14.93 seconds.** Coverage includes:

- All five agent contracts and a complete mocked LangGraph state transition.
- Ollama timeout/fallback behavior, JSON schema payload, citation rejection, exact-source answer validation, and the no-evidence response.
- Keyword OR/AND, empty query, invalid mode, TF-IDF and hybrid results, duplicate IDs, invalid `top_k`/threshold, and semantic fallback.
- Precision@5, Recall@5, F1@5, nDCG@5, and invalid `k` handling.
- Semantic cache hit, nonfinite-cache rejection, and interrupted-batch resume.
- All six Streamlit sections via AppTest, including 10,000-row Explorer display, Sports filter (2,500 rows), and four-method/four-metric evaluation display.
- Dataset downloader overwrite protection; an existing output remained unchanged and the downloader did not invoke dataset download.

The suite emits one expected Streamlit `missing ScriptRunContext` warning in bare AppTest mode. It did not produce an app exception.

### Syntax, dependency, security, and corpus checks

- Parsed **30 Python files** with `ast.parse`: zero syntax errors.
- `python -m pip check`: **No broken requirements found.** Tested environment: Python 3.14.11, Streamlit 1.68.0, Pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.9.1.
- Secret-pattern scan: no potential secret files found.
- Git ignore checks confirmed `.env`, the virtual environment, and `data/cache/` are ignored.
- Active CSV: **10,000 rows, 10,000 unique IDs**, 2,500 per category. Both source CSV files were left unchanged.
- Embedding cache: **10,000 × 768**, all finite. Current threshold and retrieval example reports contain no IDs absent from the active corpus.
- No application/evaluation code refers to the old CSV path. The README names the preserved old file intentionally.

### Live Ollama and workflow checks

- Live semantic scoring returned 10,000 cosine scores each for “artificial intelligence,” “machine learning,” “football,” “stock market,” and “global economy.” No embedding errors occurred.
- Semantic cache reload plus first query: **2.394 s**. A new query embedding/scoring pass: **2.212 s**. Repeating the same query in-process: **0.102 s**.
- A real Ollama connection failure returned lexical results and surfaced a connection timeout; it did not return fabricated semantic scores.
- A live “football” query through the complete five-agent LangGraph workflow completed with **no workflow errors** in **120.427 s**. All five agents reported `completed`. The answer contained five factual sentences; citations were a subset of ranked DIRECT/PARTIAL IDs, and the answer validator accepted only sentences appearing verbatim in the cited article text.
- A live Streamlit form submission for “football” completed without UI exceptions and displayed cited article text.
- Invalid citations and model timeouts still trigger the source-excerpt fallback.

### Measured retrieval and resource use

The refreshed five-query benchmark measured average keyword latency of **1.239 ms** and TF-IDF latency of **12.834 ms**. A warm hybrid query took **2.636 s**. These are machine- and workload-specific measurements.

| Structure | Measured size |
|---|---:|
| 10K DataFrame | 2.71 MiB |
| Float32 embedding matrix | 29.3 MiB |
| Sparse TF-IDF matrix | 2.48 MiB |
| Python process working set with embeddings and TF-IDF loaded | 356 MiB |
| Peak working set in that measurement | 398 MiB |

The measured cold semantic build took **1,187.89 seconds**. The existing persistent cache was reused for final checks; embeddings were not unnecessarily rebuilt.

### Valid retrieval evaluation

There are 27 legacy judgments: **8 content-verified mappings and 19 unresolved records**. Only soccer currently has a complete pool (two judged IDs), so other query pools are excluded from metrics.

| Method | Precision@5 | Recall@5 | F1@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Keyword | 0.2000 | 0.5000 | 0.2857 | 0.3066 |
| TF-IDF | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Semantic-only | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Hybrid | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

These scores describe only the validated soccer pool and are too narrow to support an overall system-quality claim or recommended threshold. The 19 unresolved mappings remain excluded; candidate similarity values in the crosswalk are not relevance labels.

## Fixes applied

- Added resumable, fingerprinted semantic batch caching and cache validation.
- Added safe input bounds and duplicate handling to retrieval/ranking paths; cached preprocessing reduces repeated query-time normalization.
- Added F1@5 and nDCG@5, separated semantic-only from hybrid evaluation, and prevented metrics from using incomplete judgment pools.
- Added text evidence to the legacy crosswalk while retaining all unresolved statuses; archived prior stale evaluation outputs before regeneration.
- Constrained Ollama answer JSON with a schema and require one cited DIRECT/PARTIAL article whose text contains the full accepted claim. Content Analysis now emits classifications and verbatim source material rather than unverified factual prose.
- Added 23 repeatable unit/UI tests, a setup/evaluation README, this final report, and a Phase 1 audit.
- Added a dataset downloader guard to prevent accidental overwrites.

## Remaining issues

1. Nineteen original judgments remain unresolved. Obtain human review before reporting metrics for the other queries.
2. Only one complete two-document query pool is available, and all semantic/hybrid metrics for that pool are zero. Broader quality and threshold conclusions are untested.
3. Cold semantic indexing and live answer generation are slow on the tested machine: about 19.8 minutes and 120 seconds, respectively.
4. The model-generated evidence classifications still need broader human evaluation. Exact-source answer validation prevents novel factual wording, but it cannot guarantee that an LLM assigned the correct DIRECT/PARTIAL/IRRELEVANT label.
5. No concurrent multi-session load test or cross-platform CI run was performed. Requirements use minimum versions rather than a locked environment.

## Run commands

```powershell
streamlit run app.py
python -B -m unittest discover -v
python -m evaluation.compare_search
python -m evaluation.retrieval_metrics
python -m evaluation.threshold_sweep
python -m evaluation.inspect_retrieval --threshold 0.12
```

No Git commit or push was made.
