import tempfile
import unittest
from pathlib import Path

import pandas as pd

from evaluation.annotation_workflow import ANNOTATION_COLUMNS, load_annotations, save_query_annotations


class HumanAnnotationWorkflowTests(unittest.TestCase):
    def _write_fixture(self, path):
        pd.DataFrame([
            {"query_id": "Q1", "query": "election", "document_id": "DOC_00001",
             "document_text": "Article one.", "category": "World", "relevance_grade": "", "reviewer_notes": ""},
            {"query_id": "Q1", "query": "election", "document_id": "DOC_00002",
             "document_text": "Article two.", "category": "World", "relevance_grade": "", "reviewer_notes": ""},
            {"query_id": "Q2", "query": "markets", "document_id": "DOC_00003",
             "document_text": "Article three.", "category": "Business", "relevance_grade": "", "reviewer_notes": ""},
        ], columns=ANNOTATION_COLUMNS).to_csv(path, index=False)

    def test_loads_existing_root_annotations_without_changing_persisted_data(self):
        path = Path(__file__).resolve().parents[1] / "evaluation" / "benchmark" / "human_relevance_annotations.csv"
        frame = load_annotations(path)
        persisted = pd.read_csv(path, keep_default_na=False, dtype=str)
        self.assertEqual(list(frame.columns), ANNOTATION_COLUMNS)
        self.assertEqual(len(frame), 506)
        pd.testing.assert_frame_equal(frame, persisted)
        self.assertTrue(frame["relevance_grade"].isin(["", "0", "1", "2"]).all())

    def test_blank_annotation_fixture_loads_without_assigned_grades(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.csv"
            self._write_fixture(path)
            frame = load_annotations(path)
            self.assertEqual(list(frame.columns), ANNOTATION_COLUMNS)
            self.assertTrue(frame["relevance_grade"].eq("").all())

    def test_save_and_reload_changes_only_grades_and_notes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.csv"
            self._write_fixture(path)
            before = load_annotations(path)
            # An earlier annotation in a different query must survive this save.
            before.loc[before["query_id"] == "Q2", "relevance_grade"] = "1"
            before.loc[before["query_id"] == "Q2", "reviewer_notes"] = "Existing human note."
            before.to_csv(path, index=False)
            before = load_annotations(path)
            saved = save_query_annotations(path, "Q1", {
                "DOC_00001": {"relevance_grade": "2", "reviewer_notes": "Directly answers."},
                "DOC_00002": {"relevance_grade": "0", "reviewer_notes": "Keyword overlap only."},
            })
            reloaded = load_annotations(path)
            pd.testing.assert_frame_equal(saved, reloaded)
            for column in ("query_id", "query", "document_id", "document_text", "category"):
                self.assertEqual(before[column].tolist(), reloaded[column].tolist())
            self.assertEqual(reloaded.loc[0, "relevance_grade"], "2")
            self.assertEqual(reloaded.loc[1, "reviewer_notes"], "Keyword overlap only.")
            self.assertEqual(reloaded.loc[2, "relevance_grade"], "1")
            self.assertEqual(reloaded.loc[2, "reviewer_notes"], "Existing human note.")

    def test_rejects_incomplete_or_invalid_query_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.csv"
            self._write_fixture(path)
            with self.assertRaisesRegex(ValueError, "every candidate"):
                save_query_annotations(path, "Q1", {"DOC_00001": "1"})
            with self.assertRaisesRegex(ValueError, "Invalid relevance grade"):
                save_query_annotations(path, "Q1", {"DOC_00001": "3", "DOC_00002": "1"})
            self.assertTrue(load_annotations(path).loc[:1, "relevance_grade"].eq("").all())


if __name__ == "__main__":
    unittest.main()
