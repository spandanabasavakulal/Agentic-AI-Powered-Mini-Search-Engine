import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from evaluation.annotation_workflow import load_annotations


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
PAGES = [
    "AI News Search",
    "Dataset Analysis",
    "Search Analytics",
    "Retrieval Evaluation",
    "Agent Monitoring",
    "Dataset Explorer",
    "Human Relevance Annotation",
]


class DashboardAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = AppTest.from_file(str(APP_PATH), default_timeout=90).run(timeout=90)

    def test_all_dashboard_sections_render_without_exceptions(self):
        self.assertEqual(len(self.app.exception), 0)
        for page in PAGES:
            with self.subTest(page=page):
                self.app.radio[0].set_value(page).run(timeout=90)
                self.assertEqual(len(self.app.exception), 0)
                self.assertEqual(self.app.title[0].value, page)

    def test_explorer_shows_and_filters_all_records(self):
        self.app.radio[0].set_value("Dataset Explorer").run(timeout=90)
        self.assertEqual(self.app.dataframe[0].value.shape, (10000, 4))
        self.app.selectbox[0].set_value("Sports").run(timeout=90)
        filtered = self.app.dataframe[0].value
        self.assertEqual(filtered.shape, (2500, 4))
        self.assertEqual(set(filtered["category"]), {"Sports"})
        self.assertEqual(len(self.app.exception), 0)

    def test_evaluation_displays_all_retrievers_and_four_metrics(self):
        self.app.radio[0].set_value("Retrieval Evaluation").run(timeout=90)
        frames = [element.value for element in self.app.dataframe]
        benchmark = next(frame for frame in frames if "Eligible queries" in frame.columns)
        self.assertEqual(set(benchmark["Method"]), {"keyword", "tfidf", "semantic", "hybrid"})
        self.assertEqual(set(benchmark["Eligible queries"]), {1})
        self.assertTrue({"Precision@5", "Recall@5", "F1@5", "nDCG@5", "MRR", "MAP"}.issubset(benchmark.columns))
        metrics = {item.label: item.value for item in self.app.metric}
        self.assertEqual(metrics["Benchmark queries"], "20")
        self.assertEqual(metrics["Candidate records"], "506")
        self.assertEqual(metrics["Fully judged queries"], "1")
        self.assertEqual(metrics["Incomplete queries"], "19")
        self.assertEqual(metrics["Annotations complete"], "4.2%")
        result = next(frame for frame in frames if "Semantic F1@5" in frame.columns)
        for column in (
            "Keyword Precision@5", "TF-IDF Recall@5", "Semantic F1@5", "Hybrid nDCG@5",
        ):
            self.assertIn(column, result.columns)
        self.assertEqual(len(result), 1)  # the legacy soccer evaluation remains a separate section
        self.assertTrue(any("Legacy relevance-judgment evaluation (soccer)" in item.value for item in self.app.subheader))
        self.assertEqual(len(self.app.exception), 0)

    def test_missing_generated_candidate_pool_shows_info_and_keeps_legacy_results(self):
        candidate_path = APP_PATH.parent / "evaluation" / "benchmark" / "run_20261211" / "candidate_pool.csv"
        path_type = type(candidate_path)
        original_is_file = path_type.is_file

        def report_candidate_missing(path):
            if path == candidate_path:
                return False
            return original_is_file(path)

        with patch.object(path_type, "is_file", report_candidate_missing):
            self.app.radio[0].set_value("Retrieval Evaluation").run(timeout=90)

        self.assertEqual(len(self.app.exception), 0)
        self.assertTrue(any("expanded human-judged benchmark candidate pool is unavailable" in item.value.lower() for item in self.app.info))
        self.assertTrue(any("Legacy relevance-judgment evaluation (soccer)" in item.value for item in self.app.subheader))
        legacy_results = next(frame for frame in (element.value for element in self.app.dataframe) if "Semantic F1@5" in frame.columns)
        self.assertEqual(len(legacy_results), 1)

    def test_annotation_page_shows_query_picker_and_progress_without_error(self):
        self.app.radio[0].set_value("Human Relevance Annotation").run(timeout=90)
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(self.app.title[0].value, "Human Relevance Annotation")
        annotation_path = APP_PATH.parent / "evaluation" / "benchmark" / "human_relevance_annotations.csv"
        annotations = load_annotations(annotation_path)
        completed = int(annotations["relevance_grade"].isin(["0", "1", "2"]).sum())
        expected_progress = f"{completed}/{len(annotations)} articles graded"
        self.assertTrue(any(expected_progress in item.proto.text for item in self.app.progress))
        first_query_id = annotations.iloc[0]["query_id"]
        first_query = annotations[annotations["query_id"] == first_query_id]
        query_completed = int(first_query["relevance_grade"].isin(["0", "1", "2"]).sum())
        expected_query_progress = f"**Progress for this query:** {query_completed}/{len(first_query)} candidates graded"
        self.assertIn(expected_query_progress, [item.value for item in self.app.markdown])
        self.assertTrue(any("Choose a benchmark query" in item.label for item in self.app.selectbox))


if __name__ == "__main__":
    unittest.main()
