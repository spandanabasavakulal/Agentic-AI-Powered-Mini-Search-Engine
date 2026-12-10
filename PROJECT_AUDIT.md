# Project Audit

Date: 2026-12-10

## Scope and method

Reviewed the project source tree, five agents, LangGraph graph, lexical and semantic search modules, Streamlit pages, evaluation scripts and artifacts, dataset loader/downloader, dependency list, and Git ignore rules. Parsed all 25 project Python files with `ast.parse`; no syntax errors were found. Inspected the dataset and report CSV schemas and document IDs without editing either source CSV.

## Current baseline

- The active AG News CSV contains 10,000 rows, 10,000 unique IDs (`DOC_00001`–`DOC_10000`), and 2,500 rows in each category.
- The five-agent LangGraph graph is wired in the required order: Query Understanding → Document Retrieval → Ranking → Content Analysis → Answer Generation.
- Search and semantic components are implemented. The semantic embedding cache is fingerprinted, persistent, and ignored by Git. A prior live measurement found 10,000 768-dimensional embeddings; the cold build took about 1,188 seconds and a cache reload about 2.6 seconds.
- Eight of the original 27 relevance judgments have content-verified mappings. Nineteen are unresolved. Only the soccer judgment pool is marked complete and included in current metrics.
- No `README.md`, automated test suite, or test configuration exists. All 25 Python files parse, but this is not a substitute for behavior tests.

## Findings by priority

### Critical

1. **Citation membership is not claim entailment validation.** Answer Generation ensures a cited ID is among the supplied articles and was classified DIRECT/PARTIAL. It does not verify that the cited article supports the generated sentence. A fabricated or overstated sentence can therefore pass if it cites an allowed article. The recent live example happened to match its source excerpts, but the implementation does not enforce that generally.
2. **Content Analysis summaries are not fully source-validated.** Classification parsing is conservative for Answer Generation, but the free-form analysis is displayed to the user. `_sanitize_analysis_consistency` filters some cited summary lines while leaving uncited summary text, so unsupported model prose can remain visible.

### High

1. **Evaluation coverage is too small for broad comparisons.** Only one query has a complete, verified judgment set. Existing results therefore support a soccer-only measurement, not a project-wide average. The current metrics script calculates Precision@5 and Recall@5 only; F1@5 and nDCG@5 are not implemented. It does not report semantic-only retrieval separately from hybrid retrieval.
2. **Some committed-looking evaluation artifacts are stale for the 10K corpus.** `threshold_sweep.csv` contains old three-digit IDs (24 distinct IDs absent from the active dataset), and `retrieval_test_examples.md` contains 19 old IDs, all absent from the active dataset. These artifacts must be regenerated or clearly marked stale before demonstration. `retrieval_quality.csv` has one current row for the complete soccer judgments.
3. **No repeatable test suite or setup guide.** There are no test files, and no README explains installation, Ollama setup, evaluation rules, or the known ground-truth limitation. This makes regressions and project setup hard to reproduce.
4. **Cold semantic indexing blocks the first semantic search for a long time.** The tested 10K cold build took about 19.8 minutes. The persisted cache reduces later loads to about 2.6 seconds. The app initializes the graph without eagerly embedding, so the delay appears on the first semantic query.
5. **Ranking scans the full DataFrame in Python.** `RankingAgent.rank` iterates all documents with `iterrows()` after computing full-corpus TF-IDF scores and semantic scores. Prior measured hybrid-ranking node times were around six seconds per query on this machine. This can be reduced by vectorized/array-based filtering and avoiding repeated per-alias full-corpus scoring.

### Medium

1. **Embedding cache validation is incomplete.** Cache identity checks the model tag, document IDs, and text fingerprint and verifies row count, but does not reject non-finite vectors or enforce the expected embedding width. A malformed cache can be accepted and fail later during cosine scoring instead of being rebuilt.
2. **Cached application services contain mutable agent state.** `st.cache_resource` shares one workflow and its agents across Streamlit sessions. Agents store `last_status`, `last_error`, and diagnostics on instances; concurrent sessions could overwrite that telemetry.
3. **Input edge cases are inconsistently guarded.** The UI blocks blank queries, but underlying workflow/search APIs do not uniformly validate query types or top-k values. For example, zero or negative `top_k` values are not handled explicitly by TF-IDF search.
4. **Dataset downloader overwrites the active CSV path.** Running `download_dataset.py` writes directly to `data/raw/ag_news_10000.csv`. It is not part of normal application startup, but lacks a separate output option or overwrite guard.
5. **Dependency versions are open-ended.** `requirements.txt` lists lower bounds only and does not state a supported Python version or provide a lock file, so environment reproduction can vary.
6. **Metrics do not currently expose the mapping audit in the UI.** The crosswalk exists on disk, but the dashboard only filters to complete query pools; it does not display the unresolved judgment list or explain the resulting one-query coverage.

### Low

1. **Ranking contains a dead method-label branch.** The final `else` branch for “semantic + lexical coverage” is unreachable because preceding conditions exhaust the `raw_lexical` cases.
2. **Search/evaluation scripts use console prints rather than structured logging.** This is adequate for local use but makes longer embedding and evaluation runs harder to monitor and diagnose.

## Existing evaluation snapshot

The current `retrieval_quality.csv` contains only the validated soccer query:

| Method | Precision@5 | Recall@5 |
|---|---:|---:|
| Keyword | 0.20 | 0.50 |
| TF-IDF | 0.00 | 0.00 |
| Hybrid | 0.00 | 0.00 |

These are valid only for the two mapped soccer judgments. They must not be generalized to the other four query pools while their 19 judgments remain unresolved.

## Recommended sequence

1. Preserve the original 27 judgments and crosswalk; review unresolved articles by text and keep uncertain mappings unresolved.
2. Expand the evaluator with F1@5, nDCG@5, and a distinct semantic-only run; restrict every metric to complete verified query pools.
3. Regenerate the stale threshold sweep and retrieval examples against the active dataset, with corpus fingerprint/date and semantic status recorded.
4. Add behavior tests for retrieval edge cases, cache hit/miss/corruption/resume, classification parsing, claim grounding, Ollama failure paths, and all six Streamlit pages.
5. Add a claim-level support check before accepting generated factual sentences; preserve the current excerpt fallback on failed checks.
6. Document setup, model installation, measured performance, evaluation limits, and known first-query cold-index time in a README.

## Audit limitations

This phase was an inspection, not a claim that all runtime paths pass. The phase verified syntax and dataset/report structure; later phases must run the specific search, agent, evaluation, cache, and dashboard tests before any final completion claim. No dataset file was changed and no Git commit or push was made.
