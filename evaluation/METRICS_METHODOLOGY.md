# Retrieval Evaluation Methodology

## Judgment handling

The original 27 manually judged records are preserved in `relevance_judgments_legacy.py`. `relevance_judgment_crosswalk.csv` records the eight content-verified mappings and 19 unresolved legacy records. Character n-gram similarity is included only to help locate candidate texts; it is not a relevance score and is never used to mark a candidate relevant. Unresolved IDs remain out of the active query pools.

Only query pools named in `COMPLETE_JUDGMENT_QUERIES` are scored. At present, soccer is the only complete pool, with two content-verified relevant IDs. The other three active query pools contain some verified mappings, but are incomplete and excluded from evaluation.

## Metrics

All metrics use binary relevance and `k=5`:

- Precision@5 = relevant unique results among the first five divided by five.
- Recall@5 = relevant unique results among the first five divided by the size of the complete relevant set.
- F1@5 = harmonic mean of Precision@5 and Recall@5.
- nDCG@5 = binary-gain discounted cumulative gain normalized by the ideal ranking for the complete relevant set.

Duplicate document IDs count once. A nonpositive `k` is rejected. Empty relevant sets score zero, but are not part of the current evaluation.

## Compared systems

- **Keyword:** inverted-index OR search, ordered by number of distinct matched query terms and then document ID.
- **TF-IDF:** top five raw cosine-ranked documents.
- **Semantic:** top five raw cosine-ranked documents from `nomic-embed-text:latest` over the full corpus.
- **Hybrid:** the current ranking agent with the configured relevance threshold (0.12 in `retrieval_metrics.py`), lexical expansion, and semantic scores.

If Ollama semantic scoring fails, semantic and hybrid metrics are written as unavailable (`NaN`), rather than describing a lexical fallback as semantic performance.

## Current limitations

The current metric row describes one query and two relevant documents. This is too little evidence for a broad performance claim or threshold recommendation. The old threshold sweep and retrieval example report must be regenerated for the active 10K corpus; their current document IDs belong to the former corpus. Do not compare new metrics to those stale values.
