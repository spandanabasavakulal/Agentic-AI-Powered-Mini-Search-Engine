import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
PAGES = [
    "AI News Search",
    "Dataset Analysis",
    "Search Analytics",
    "Retrieval Evaluation",
    "Agent Monitoring",
    "Dataset Explorer",
]


class DashboardAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = AppTest.from_file(str(APP_PATH), default_timeout=90).run(timeout=90)

    def test_all_six_sections_render_without_exceptions(self):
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
        result = next(frame for frame in frames if "Semantic F1@5" in frame.columns)
        for column in (
            "Keyword Precision@5", "TF-IDF Recall@5", "Semantic F1@5", "Hybrid nDCG@5",
        ):
            self.assertIn(column, result.columns)
        self.assertEqual(len(result), 1)  # only the complete soccer pool is scored
        self.assertEqual(len(self.app.exception), 0)


if __name__ == "__main__":
    unittest.main()
