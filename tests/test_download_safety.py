import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import download_dataset


class DatasetDownloadSafetyTests(unittest.TestCase):
    def test_existing_output_is_not_overwritten_without_force(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "existing.csv"
            target.write_text("preserve this content", encoding="utf-8")
            with patch("sys.argv", ["download_dataset.py", "--output", str(target)]):
                with patch("download_dataset.load_dataset") as load_dataset:
                    with self.assertRaises(SystemExit):
                        download_dataset.main()
                    load_dataset.assert_not_called()
            self.assertEqual(target.read_text(encoding="utf-8"), "preserve this content")


if __name__ == "__main__":
    unittest.main()
