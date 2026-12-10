"""Download a balanced AG News sample without accidental overwrite."""
import argparse
from pathlib import Path

import pandas as pd
from datasets import load_dataset


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Download a balanced 10,000-row AG News CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "raw" / "ag_news_10000.csv",
        help="Destination CSV (default: data/raw/ag_news_10000.csv)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow replacing an existing destination CSV.",
    )
    args = parser.parse_args()
    output_path = args.output.expanduser().resolve()
    if output_path.exists() and not args.force:
        parser.error(
            f"destination already exists: {output_path}; choose --output or pass --force to replace it"
        )

    print("Loading AG News dataset...")
    dataset = load_dataset("fancyzhx/ag_news")
    frame = pd.DataFrame(dataset["train"])

    categories = {
        0: "World",
        1: "Sports",
        2: "Business",
        3: "Sci/Tech",
    }
    balanced_data = []
    for label in categories:
        category_frame = frame[frame["label"] == label]
        balanced_data.append(category_frame.sample(n=2500, random_state=42))

    final_frame = pd.concat(balanced_data, ignore_index=True)
    final_frame = final_frame.sample(frac=1, random_state=42).reset_index(drop=True)
    final_frame["category"] = final_frame["label"].map(categories)
    final_frame["document_id"] = [f"DOC_{index + 1:05d}" for index in range(len(final_frame))]
    final_frame = final_frame[["document_id", "text", "category", "label"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_frame.to_csv(output_path, index=False)
    print("\nDataset downloaded successfully!")
    print("Total documents:", len(final_frame))
    print("\nCategory distribution:")
    print(final_frame["category"].value_counts())
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
