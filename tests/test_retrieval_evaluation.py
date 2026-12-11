import unittest
import json
import tempfile
from pathlib import Path

import pandas as pd

from evaluation.benchmark_metrics import (
    METRICS,
    calculate_query_metrics,
    evaluate_candidate_pool,
)
from evaluation.build_retrieval_benchmark import build_candidate_pool
from evaluation.evaluate_retrieval_benchmark import evaluate_files


class FixedSemanticSearch:
    model = "test-semantic"
    error = None
    cache_dir = "memory"

    def score_documents(self, query, documents):
        self.error = None
        return {str(document_id): 0.8 for document_id in documents["document_id"]}


class RetrievalEvaluationTests(unittest.TestCase):
    def test_metric_calculations_use_graded_gain_and_unique_rank_order(self):
        result = calculate_query_metrics(
            ["D2", "D2", "D1", "D3"],
            {"D1": 1, "D2": 2, "D3": 0},
            k=5,
        )
        self.assertEqual(result["status"], "scored")
        self.assertAlmostEqual(result["Precision@5"], 0.4)
        self.assertAlmostEqual(result["Recall@5"], 1.0)
        self.assertAlmostEqual(result["F1@5"], 4 / 7)
        self.assertAlmostEqual(result["MRR"], 1.0)
        self.assertAlmostEqual(result["MAP"], 1.0)
        self.assertGreater(result["nDCG@5"], 0.0)
        self.assertLessEqual(result["nDCG@5"], 1.0)

    def test_empty_judgments_are_unavailable_not_zero(self):
        result = calculate_query_metrics(["D1"], {}, k=5)
        self.assertEqual(result["status"], "no_judgments")
        self.assertTrue(all(result[metric] is None for metric in METRICS))

    def test_fully_reviewed_query_with_no_relevant_documents_is_explicit(self):
        result = calculate_query_metrics(["D1", "D2"], {"D1": 0, "D2": 0})
        self.assertEqual(result["status"], "no_relevant_documents")
        self.assertTrue(all(result[metric] is None for metric in METRICS))

    def test_duplicate_ranked_document_ids_count_once(self):
        result = calculate_query_metrics(["D1", "D1", "D2"], {"D1": 2, "D2": 0}, k=5)
        self.assertEqual(result["Precision@5"], 0.2)
        self.assertEqual(result["Recall@5"], 1.0)
        self.assertEqual(result["MRR"], 1.0)

    def test_incomplete_judgment_pool_is_excluded_from_aggregates(self):
        candidates = self._candidate_frame()
        annotations = self._annotation_frame([2, ""])
        query_metrics, method_summary, _, status = evaluate_candidate_pool(candidates, annotations)
        self.assertEqual(status.iloc[0]["status"], "incomplete_judgments")
        self.assertTrue(query_metrics["Precision@5"].isna().all())
        self.assertEqual(set(method_summary["query_count"]), {0})

    def test_correct_ranking_order_and_category_aggregation(self):
        candidates = self._candidate_frame()
        candidates.loc[candidates.document_id == "D1", "tfidf_rank"] = 1
        candidates.loc[candidates.document_id == "D2", "tfidf_rank"] = 2
        annotations = self._annotation_frame([2, 0])
        query_metrics, method_summary, category_summary, status = evaluate_candidate_pool(candidates, annotations)
        tfidf = query_metrics[query_metrics.method == "tfidf"].iloc[0]
        self.assertEqual(tfidf["method_status"], "scored")
        self.assertEqual(tfidf["MRR"], 1.0)
        self.assertEqual(tfidf["Precision@5"], 0.2)
        self.assertEqual(status.iloc[0]["status"], "complete")
        self.assertIn("World", set(category_summary["category"]))
        self.assertIn("tfidf", set(method_summary["method"]))

    def test_reproducible_candidate_pool_for_fixed_corpus_and_query(self):
        documents = pd.DataFrame([
            {"document_id": "DOC_00001", "category": "Business", "text": "Apple shares rose after earnings."},
            {"document_id": "DOC_00002", "category": "Business", "text": "Apple announced a new computer."},
            {"document_id": "DOC_00003", "category": "World", "text": "A court debated a new law."},
        ])
        queries = pd.DataFrame([{
            "query_id": "B01", "category": "Business", "query_type": "simple_keyword", "query": "Apple",
        }])
        first = build_candidate_pool(documents, queries, semantic_engine=FixedSemanticSearch(), top_k=2, seed=42)[0]
        second = build_candidate_pool(documents, queries, semantic_engine=FixedSemanticSearch(), top_k=2, seed=42)[0]
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first["query_id"].nunique(), 1)
        self.assertTrue(first["keyword_rank"].notna().any())
        self.assertTrue(first["tfidf_rank"].notna().any())
        self.assertTrue(first["semantic_rank"].notna().any())
        self.assertTrue(first["hybrid_rank"].notna().any())

    def test_annotation_duplicate_keys_are_rejected(self):
        candidates = self._candidate_frame()
        annotations = pd.concat([self._annotation_frame([2, 0]), self._annotation_frame([2, 0]).iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_candidate_pool(candidates, annotations)

    def test_blank_annotation_template_emits_pending_report_without_charts(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            candidates = self._candidate_frame()
            candidates.to_csv(run_dir / "candidate_pool.csv", index=False)
            annotations = self._annotation_frame(["", ""])
            annotations.to_csv(run_dir / "human_relevance_annotations.csv", index=False)
            (run_dir / "run_metadata.json").write_text(json.dumps({"document_count": 3}), encoding="utf-8")
            output = run_dir / "report.md"
            _, summary, _, statuses, charts, report_path = evaluate_files(run_dir, report_path=output)
            self.assertEqual(len(statuses), 1)
            self.assertEqual(statuses.iloc[0]["status"], "incomplete_judgments")
            self.assertEqual(set(summary["query_count"]), {0})
            self.assertEqual(charts, [])
            self.assertIn("Charts are pending complete human annotation", report_path.read_text(encoding="utf-8"))

    @staticmethod
    def _candidate_frame():
        return pd.DataFrame([
            {"query_id": "W01", "query": "election", "query_category": "World", "document_id": "D1",
             "keyword_rank": 2, "tfidf_rank": 1, "semantic_rank": 2, "hybrid_rank": 1},
            {"query_id": "W01", "query": "election", "query_category": "World", "document_id": "D2",
             "keyword_rank": 1, "tfidf_rank": 2, "semantic_rank": 1, "hybrid_rank": 2},
        ])

    @staticmethod
    def _annotation_frame(grades):
        return pd.DataFrame([
            {"query_id": "W01", "query": "election", "document_id": "D1", "relevance_grade": grades[0]},
            {"query_id": "W01", "query": "election", "document_id": "D2", "relevance_grade": grades[1]},
        ])


if __name__ == "__main__":
    unittest.main()
