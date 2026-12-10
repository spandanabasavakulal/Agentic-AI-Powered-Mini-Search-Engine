"""Measure hybrid retrieval at configured score thresholds against existing judgments."""
from pathlib import Path

import pandas as pd

from agents.ranking_agent import RankingAgent
from evaluation.relevance_judgments import RELEVANCE_JUDGMENTS, COMPLETE_JUDGMENT_QUERIES
from evaluation.judgment_validation import require_valid_relevance_judgments
from evaluation.retrieval_metrics import precision_at_k, recall_at_k, f1_at_k, ndcg_at_k
from search_engine.inverted_index import InvertedIndex
from search_engine.keyword_search import KeywordSearch
from search_engine.tfidf_search import TFIDFSearch


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "ag_news_10000.csv"
OUTPUT_PATH = ROOT / "evaluation" / "threshold_sweep.csv"
THRESHOLDS = (0.10, 0.12, 0.15, 0.20)


def evaluate_thresholds(thresholds=THRESHOLDS, semantic_enabled=True):
    documents = pd.read_csv(DATA_PATH).fillna("")
    require_valid_relevance_judgments(RELEVANCE_JUDGMENTS, documents["document_id"])
    complete_judgments = {
        query: ids for query, ids in RELEVANCE_JUDGMENTS.items()
        if query in COMPLETE_JUDGMENT_QUERIES
    }
    if not complete_judgments:
        raise ValueError("No complete, content-verified judgment sets are available for threshold evaluation")
    inverted_index = InvertedIndex()
    inverted_index.build_index(documents)
    keyword_engine = KeywordSearch(inverted_index)
    tfidf = TFIDFSearch()
    tfidf.build_index(documents)
    ranker = RankingAgent(tfidf)
    rows = []

    for query, relevant_ids in complete_judgments.items():
        keyword_candidates, _ = keyword_engine.search(query, mode="OR")
        for threshold in thresholds:
            result = ranker.rank(
                query,
                candidate_ids=keyword_candidates,
                top_k=10,
                minimum_relevance=threshold,
                semantic_enabled=semantic_enabled,
            )
            retrieved = result["ranked_documents"]
            ids = [str(row["document_id"]) for row in retrieved]
            can_score = not result["semantic_error"] if semantic_enabled else True
            rows.append({
                "Query": query,
                "Threshold": threshold,
                "Precision@5": precision_at_k(ids, relevant_ids, k=5) if can_score else float("nan"),
                "Recall@5": recall_at_k(ids, relevant_ids, k=5) if can_score else float("nan"),
                "F1@5": f1_at_k(ids, relevant_ids, k=5) if can_score else float("nan"),
                "nDCG@5": ndcg_at_k(ids, relevant_ids, k=5) if can_score else float("nan"),
                "Retrieved Count": len(ids),
                "Top 5 IDs": ", ".join(ids[:5]),
                "Semantic Enabled": result["semantic_enabled"],
                "Semantic Error": result["semantic_error"] or "",
            })

    results = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)
    summary = results.groupby("Threshold", as_index=False).agg(
        Queries=("Query", "count"),
        **{
            "Mean Precision@5": ("Precision@5", "mean"),
            "Mean Recall@5": ("Recall@5", "mean"),
            "Mean Retrieved Count": ("Retrieved Count", "mean"),
        },
    )
    return results, summary


def main():
    results, summary = evaluate_thresholds()
    print("HYBRID RETRIEVAL THRESHOLD SWEEP — EXISTING JUDGMENTS, k=5")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nSaved per-query measurements to {OUTPUT_PATH.relative_to(ROOT)}")
    print("No relevance judgments were changed.")
    if results["Semantic Error"].astype(bool).any():
        print("WARNING: Some embedding calls failed; inspect the Semantic Error column.")


if __name__ == "__main__":
    main()
