# Retrieval Evaluation Report

## Experimental setup

- Corpus size recorded for this run: **10000 documents**.
- Benchmark queries: **20** across Business, Sci/Tech, Sports, World.
- Candidate pool: **506 query-document pairs**; each retrieval system contributed up to 10 results per query.
- Metric cutoff: **k=5**.
- Reproducibility seed recorded: **42** (no randomized sampling is used by the four rankers).
- Semantic model recorded: **nomic-embed-text:latest**; semantic API failures in the candidate run: **0**.
- Retrieved-result counts across all queries: keyword: 195 (fewer than 10 for 1 queries); tfidf: 195 (fewer than 10 for 1 queries); semantic: 200 (fewer than 10 for 0 queries); hybrid: 170 (fewer than 10 for 4 queries).
- Methods: inverted-index Keyword OR, TF-IDF cosine, Nomic semantic cosine, and the current Hybrid RankingAgent.
- Scores are compared within each retriever's ranking. Raw score scales differ across methods and are not interpreted as probabilities.
- The semantic corpus embedding cache is managed by the existing OllamaSemanticSearch implementation and was reused; no corpus embedding regeneration was triggered by this benchmark.

## Benchmark queries

| query_id | category | query_type | query |
| --- | --- | --- | --- |
| W01 | World | simple_keyword | Iraq election |
| W02 | World | natural_language | How are governments responding to international conflicts? |
| W03 | World | conceptual | democratic transitions and political reform |
| W04 | World | multi_concept | economic sanctions and diplomatic negotiations |
| W05 | World | specific_entity | United Nations |
| S01 | Sports | simple_keyword | football World Cup |
| S02 | Sports | natural_language | How are football teams preparing for international tournaments? |
| S03 | Sports | conceptual | international women's soccer |
| S04 | Sports | multi_concept | football injuries and team performance |
| S05 | Sports | specific_entity | Landon Donovan |
| B01 | Business | simple_keyword | stock market |
| B02 | Business | natural_language | How are global stock markets responding to economic uncertainty? |
| B03 | Business | conceptual | mergers and corporate earnings |
| B04 | Business | multi_concept | oil prices and airline profits |
| B05 | Business | specific_entity | Microsoft |
| T01 | Sci/Tech | simple_keyword | artificial intelligence |
| T02 | Sci/Tech | natural_language | What are the latest developments in artificial intelligence and robotics? |
| T03 | Sci/Tech | conceptual | wireless networking and broadband technology |
| T04 | Sci/Tech | multi_concept | computer security and software vulnerabilities |
| T05 | Sci/Tech | specific_entity | Google |

## Judgment status

- Annotation source: `C:\Users\HP\Desktop\Agentic AI-Powered Mini Search Engine\evaluation\benchmark\human_relevance_annotations.csv`.
- Fully annotated queries with at least one relevant pooled candidate: **1**.
- Incomplete queries excluded from aggregates: **19**.
- Fully annotated queries with no relevant pooled candidate: **0**; reported without undefined metrics and excluded from aggregates.
- Grades are read only from the human annotation CSV. This script does not infer labels from retrieval methods, article categories, or language models.
- Recall and MAP are **pooled**: their denominator includes judged relevant candidates found by at least one method's top-10 pool. They are not full-corpus recall/MAP.

## Metric definitions

- Precision@5: number of grade-1/2 results in the first five unique ranked results divided by five.
- Recall@5: grade-1/2 results in the first five divided by all grade-1/2 documents in the fully judged pooled candidate set.
- F1@5: harmonic mean of Precision@5 and Recall@5.
- nDCG@5: graded gain `2^grade - 1`, discounted by `log2(rank + 1)` and normalized by the ideal grade ordering.
- MRR: reciprocal rank of the first grade-1/2 result.
- MAP: average precision over each method's unique ranked list (up to its top-10 pool), divided by the number of relevant pooled candidates.
- Duplicate ranked IDs count once. Queries with missing grades are excluded. Queries with no grade-1/2 candidates have undefined metrics, not fabricated zero scores.

## Method-wise comparison

| method | query_count | Precision@5 | Recall@5 | F1@5 | nDCG@5 | MRR | MAP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| keyword | 1 | 0.2000 | 0.0714 | 0.1053 | 0.1461 | 0.2500 | 0.1325 |
| tfidf | 1 | 1.0000 | 0.3571 | 0.5263 | 0.7021 | 1.0000 | 0.6188 |
| semantic | 1 | 1.0000 | 0.3571 | 0.5263 | 0.6312 | 1.0000 | 0.4684 |
| hybrid | 1 | 1.0000 | 0.3571 | 0.5263 | 0.7021 | 1.0000 | 0.6188 |

## Category-wise comparison

| category | method | query_count | Precision@5 | Recall@5 | F1@5 | nDCG@5 | MRR | MAP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Business | keyword | 0 |  |  |  |  |  |  |
| Business | tfidf | 0 |  |  |  |  |  |  |
| Business | semantic | 0 |  |  |  |  |  |  |
| Business | hybrid | 0 |  |  |  |  |  |  |
| Sci/Tech | keyword | 0 |  |  |  |  |  |  |
| Sci/Tech | tfidf | 0 |  |  |  |  |  |  |
| Sci/Tech | semantic | 0 |  |  |  |  |  |  |
| Sci/Tech | hybrid | 0 |  |  |  |  |  |  |
| Sports | keyword | 0 |  |  |  |  |  |  |
| Sports | tfidf | 0 |  |  |  |  |  |  |
| Sports | semantic | 0 |  |  |  |  |  |  |
| Sports | hybrid | 0 |  |  |  |  |  |  |
| World | keyword | 1 | 0.2000 | 0.0714 | 0.1053 | 0.1461 | 0.2500 | 0.1325 |
| World | tfidf | 1 | 1.0000 | 0.3571 | 0.5263 | 0.7021 | 1.0000 | 0.6188 |
| World | semantic | 1 | 1.0000 | 0.3571 | 0.5263 | 0.6312 | 1.0000 | 0.4684 |
| World | hybrid | 1 | 1.0000 | 0.3571 | 0.5263 | 0.7021 | 1.0000 | 0.6188 |

## Query-wise results

| query_id | category | method | method_status | Precision@5 | Recall@5 | F1@5 | nDCG@5 | MRR | MAP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B01 | Business | keyword | incomplete_judgments |  |  |  |  |  |  |
| B01 | Business | tfidf | incomplete_judgments |  |  |  |  |  |  |
| B01 | Business | semantic | incomplete_judgments |  |  |  |  |  |  |
| B01 | Business | hybrid | incomplete_judgments |  |  |  |  |  |  |
| B02 | Business | keyword | incomplete_judgments |  |  |  |  |  |  |
| B02 | Business | tfidf | incomplete_judgments |  |  |  |  |  |  |
| B02 | Business | semantic | incomplete_judgments |  |  |  |  |  |  |
| B02 | Business | hybrid | incomplete_judgments |  |  |  |  |  |  |
| B03 | Business | keyword | incomplete_judgments |  |  |  |  |  |  |
| B03 | Business | tfidf | incomplete_judgments |  |  |  |  |  |  |
| B03 | Business | semantic | incomplete_judgments |  |  |  |  |  |  |
| B03 | Business | hybrid | incomplete_judgments |  |  |  |  |  |  |
| B04 | Business | keyword | incomplete_judgments |  |  |  |  |  |  |
| B04 | Business | tfidf | incomplete_judgments |  |  |  |  |  |  |
| B04 | Business | semantic | incomplete_judgments |  |  |  |  |  |  |
| B04 | Business | hybrid | incomplete_judgments |  |  |  |  |  |  |
| B05 | Business | keyword | incomplete_judgments |  |  |  |  |  |  |
| B05 | Business | tfidf | incomplete_judgments |  |  |  |  |  |  |
| B05 | Business | semantic | incomplete_judgments |  |  |  |  |  |  |
| B05 | Business | hybrid | incomplete_judgments |  |  |  |  |  |  |
| S01 | Sports | keyword | incomplete_judgments |  |  |  |  |  |  |
| S01 | Sports | tfidf | incomplete_judgments |  |  |  |  |  |  |
| S01 | Sports | semantic | incomplete_judgments |  |  |  |  |  |  |
| S01 | Sports | hybrid | incomplete_judgments |  |  |  |  |  |  |
| S02 | Sports | keyword | incomplete_judgments |  |  |  |  |  |  |
| S02 | Sports | tfidf | incomplete_judgments |  |  |  |  |  |  |
| S02 | Sports | semantic | incomplete_judgments |  |  |  |  |  |  |
| S02 | Sports | hybrid | incomplete_judgments |  |  |  |  |  |  |
| S03 | Sports | keyword | incomplete_judgments |  |  |  |  |  |  |
| S03 | Sports | tfidf | incomplete_judgments |  |  |  |  |  |  |
| S03 | Sports | semantic | incomplete_judgments |  |  |  |  |  |  |
| S03 | Sports | hybrid | incomplete_judgments |  |  |  |  |  |  |
| S04 | Sports | keyword | incomplete_judgments |  |  |  |  |  |  |
| S04 | Sports | tfidf | incomplete_judgments |  |  |  |  |  |  |
| S04 | Sports | semantic | incomplete_judgments |  |  |  |  |  |  |
| S04 | Sports | hybrid | incomplete_judgments |  |  |  |  |  |  |
| S05 | Sports | keyword | incomplete_judgments |  |  |  |  |  |  |
| S05 | Sports | tfidf | incomplete_judgments |  |  |  |  |  |  |
| S05 | Sports | semantic | incomplete_judgments |  |  |  |  |  |  |
| S05 | Sports | hybrid | incomplete_judgments |  |  |  |  |  |  |
| T01 | Sci/Tech | keyword | incomplete_judgments |  |  |  |  |  |  |
| T01 | Sci/Tech | tfidf | incomplete_judgments |  |  |  |  |  |  |
| T01 | Sci/Tech | semantic | incomplete_judgments |  |  |  |  |  |  |
| T01 | Sci/Tech | hybrid | incomplete_judgments |  |  |  |  |  |  |
| T02 | Sci/Tech | keyword | incomplete_judgments |  |  |  |  |  |  |
| T02 | Sci/Tech | tfidf | incomplete_judgments |  |  |  |  |  |  |
| T02 | Sci/Tech | semantic | incomplete_judgments |  |  |  |  |  |  |
| T02 | Sci/Tech | hybrid | incomplete_judgments |  |  |  |  |  |  |
| T03 | Sci/Tech | keyword | incomplete_judgments |  |  |  |  |  |  |
| T03 | Sci/Tech | tfidf | incomplete_judgments |  |  |  |  |  |  |
| T03 | Sci/Tech | semantic | incomplete_judgments |  |  |  |  |  |  |
| T03 | Sci/Tech | hybrid | incomplete_judgments |  |  |  |  |  |  |
| T04 | Sci/Tech | keyword | incomplete_judgments |  |  |  |  |  |  |
| T04 | Sci/Tech | tfidf | incomplete_judgments |  |  |  |  |  |  |
| T04 | Sci/Tech | semantic | incomplete_judgments |  |  |  |  |  |  |
| T04 | Sci/Tech | hybrid | incomplete_judgments |  |  |  |  |  |  |
| T05 | Sci/Tech | keyword | incomplete_judgments |  |  |  |  |  |  |
| T05 | Sci/Tech | tfidf | incomplete_judgments |  |  |  |  |  |  |
| T05 | Sci/Tech | semantic | incomplete_judgments |  |  |  |  |  |  |
| T05 | Sci/Tech | hybrid | incomplete_judgments |  |  |  |  |  |  |
| W01 | World | keyword | scored | 0.2000 | 0.0714 | 0.1053 | 0.1461 | 0.2500 | 0.1325 |
| W01 | World | tfidf | scored | 1.0000 | 0.3571 | 0.5263 | 0.7021 | 1.0000 | 0.6188 |
| W01 | World | semantic | scored | 1.0000 | 0.3571 | 0.5263 | 0.6312 | 1.0000 | 0.4684 |
| W01 | World | hybrid | scored | 1.0000 | 0.3571 | 0.5263 | 0.7021 | 1.0000 | 0.6188 |
| W02 | World | keyword | incomplete_judgments |  |  |  |  |  |  |
| W02 | World | tfidf | incomplete_judgments |  |  |  |  |  |  |
| W02 | World | semantic | incomplete_judgments |  |  |  |  |  |  |
| W02 | World | hybrid | incomplete_judgments |  |  |  |  |  |  |
| W03 | World | keyword | incomplete_judgments |  |  |  |  |  |  |
| W03 | World | tfidf | incomplete_judgments |  |  |  |  |  |  |
| W03 | World | semantic | incomplete_judgments |  |  |  |  |  |  |
| W03 | World | hybrid | incomplete_judgments |  |  |  |  |  |  |
| W04 | World | keyword | incomplete_judgments |  |  |  |  |  |  |
| W04 | World | tfidf | incomplete_judgments |  |  |  |  |  |  |
| W04 | World | semantic | incomplete_judgments |  |  |  |  |  |  |
| W04 | World | hybrid | incomplete_judgments |  |  |  |  |  |  |
| W05 | World | keyword | incomplete_judgments |  |  |  |  |  |  |
| W05 | World | tfidf | incomplete_judgments |  |  |  |  |  |  |
| W05 | World | semantic | incomplete_judgments |  |  |  |  |  |  |
| W05 | World | hybrid | incomplete_judgments |  |  |  |  |  |  |

## Charts

- [precision_at_5.html](evaluation_results/precision_at_5.html)
- [ndcg_at_5.html](evaluation_results/ndcg_at_5.html)

## Preserved prior judgment baseline

The repository's existing `evaluation/retrieval_quality.csv` record for its sole complete query (`soccer`) is shown below for context. A read-only run of the current four retrieval methods against the unchanged judged IDs reproduced these values; this single query is not a representative estimate of general system quality.

| method | Precision@5 | Recall@5 | F1@5 | nDCG@5 |
| --- | --- | --- | --- | --- |
| Keyword | 0.2000 | 0.5000 | 0.2857 | 0.3066 |
| TF-IDF | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Semantic | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Hybrid | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

The legacy crosswalk currently records 8 mapped and 19 unresolved records. Original legacy judgments and evaluation CSVs remain unchanged.

## Interpretation and limitations

No retrieval method is declared superior by construction. Compare macro averages over the same complete query set and inspect category/query-level results. Small or uneven numbers of reviewed queries should be treated as exploratory.
The pooled candidate design cannot identify documents missed by every method. For stronger recall claims, extend the pool using deeper retrieval or independent sampling and have reviewers assess those documents too.

## Reproducibility and artifact locations

- Benchmark definition: `evaluation/benchmark/query_benchmark.csv`.
- Candidate IDs, article text, method ranks and scores: `candidate_pool.csv`.
- Human grades: `human_relevance_annotations.csv`.
- Per-query, per-category, and method metrics: `evaluation_results/`.
- Existing evaluation files are not overwritten by this workflow.
