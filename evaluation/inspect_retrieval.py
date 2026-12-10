"""Generate a full-text audit report for the required retrieval examples."""
import argparse
from pathlib import Path

import pandas as pd

from agents.document_retrieval_agent import DocumentRetrievalAgent
from agents.ranking_agent import RankingAgent
from search_engine.inverted_index import InvertedIndex
from search_engine.semantic_search import OllamaSemanticSearch
from search_engine.tfidf_search import TFIDFSearch


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "ag_news_10000.csv"
DEFAULT_QUERIES = ["Artificial intelligence", "Machine learning", "Football", "Stock market", "Global economy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.12, help="Minimum hybrid cosine score (default: 0.12)")
    parser.add_argument("--output", default="evaluation/retrieval_test_examples.md", help="Markdown report path")
    parser.add_argument("--no-semantic", action="store_true", help="Run lexical TF-IDF only")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    documents = pd.read_csv(DATA_PATH).fillna("")
    index = InvertedIndex()
    index.build_index(documents)
    tfidf = TFIDFSearch()
    tfidf.build_index(documents)
    retrieval = DocumentRetrievalAgent(documents, index)
    ranker = RankingAgent(tfidf, OllamaSemanticSearch())

    lines = [
        "# Retrieval examples",
        "",
        f"Minimum relevance threshold: **{args.threshold:.2f}**",
        f"Semantic retrieval enabled: **{not args.no_semantic}**",
        "",
        "Lexical matches score 95% raw TF-IDF cosine and 5% raw Ollama cosine; semantic-only matches score 20% raw Ollama cosine (scores are not probabilities). "
        "Lexical score is the maximum of original-query cosine and 80% of the best controlled-synonym cosine. "
        "Semantic-only candidates require Ollama cosine >= 0.600. AI/ML and stock-market queries also require an exact concept alias in the article.",
        "",
    ]

    for query in DEFAULT_QUERIES:
        keyword_result = retrieval.retrieve(query)
        result = ranker.rank(
            query,
            keyword_result["keyword_candidate_ids"],
            top_k=10,
            minimum_relevance=args.threshold,
            semantic_enabled=not args.no_semantic,
        )
        lines.extend([f"## {query}", ""])
        lines.append("Retrieved IDs: " + (", ".join(row["document_id"] for row in result["ranked_documents"]) or "None"))
        lines.append("")
        if result["semantic_error"]:
            lines.extend([f"> Semantic scoring unavailable: {result['semantic_error']}", ""])
        if not result["ranked_documents"]:
            lines.extend(["No sufficiently relevant articles found in the dataset.", ""])
            continue
        for row in result["ranked_documents"]:
            semantic = f"{row['semantic_score']:.3f}" if row["semantic_score"] is not None else "unavailable"
            lines.extend([
                f"### {row['document_id']} — {row['category']}",
                "",
                f"- Relevance score: **{row['relevance_score']:.3f}**",
                f"- Lexical cosine score: **{row['lexical_score']:.3f}** (original {row['original_query_score']:.3f}; synonym {row['synonym_query_score']:.3f})",
                f"- Ollama cosine: **{semantic}**",
                f"- Why relevant: {row['relevance_explanation']}",
                "",
                "Article text:",
                "",
                "> " + row["text"].replace("\n", "\n> "),
                "",
            ])

    output_path = (ROOT / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote retrieval audit: {output_path}")


if __name__ == "__main__":
    main()
