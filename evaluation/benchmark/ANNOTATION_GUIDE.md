# Human Relevance Annotation Guide

## Purpose

Grade the relationship between each benchmark query and the full article text in `human_relevance_annotations.csv`. These are judgments for retrieval evaluation, not labels inferred from a retriever, category, LLM, or search score. Every row is a unique candidate pooled from the top 10 results of Keyword, TF-IDF, Semantic, or Hybrid retrieval.

## Relevance grades

- **0 — Irrelevant:** The article does not provide useful evidence for the query. A shared word, organization, person, category, or broad subject alone is insufficient.
- **1 — Partially relevant:** The article contains a concrete fact useful to some part of the query, but omits an important requested aspect, scope, entity, or concept.
- **2 — Highly relevant:** The article directly addresses the main subject and the important requested aspects. For multi-concept queries, it should substantively cover the combined topic rather than merely mention the concepts independently.

## Annotation procedure

1. Review the query and read the complete `document_text`.
2. Assign only `0`, `1`, or `2` in `relevance_grade`; do not infer relevance from `category` or which methods retrieved the document.
3. Add a short `reviewer_notes` explanation for ambiguous cases and partial matches.
4. Leave a grade blank if the row has not been reviewed. Do not mark a query complete until every unique candidate row for that query has a grade.
5. If reviewers disagree, record the disagreement in notes and resolve it before marking the query complete.
6. Preserve `query_id`, `query`, `document_id`, `document_text`, and `category`. Do not alter IDs or article text.

## Pool and recall limitation

The pool is the union of four systems' top-10 lists. Judging all pooled candidates yields a **pooled recall** denominator: relevant items found by at least one system. It cannot reveal relevant articles missed by every system. These scores must not be described as full-corpus recall. For stronger recall claims, extend the pool using deeper retrieval runs or a separately sampled corpus judged independently of the evaluated methods.

## Completion rules

- A query is **incomplete** if any pool row is blank or has an invalid grade. It is excluded from all aggregate metrics.
- A fully reviewed query with no grade-1 or grade-2 candidates is reported as `no_relevant_documents`; its metrics are undefined and it is excluded from macro averages.
- Judgments are human-created. The candidate builder never fills `relevance_grade` and never invokes an LLM to create labels.
