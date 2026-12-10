
from datasets import load_dataset
import pandas as pd
import os

print("Loading AG News dataset...")

dataset = load_dataset("fancyzhx/ag_news")
df = pd.DataFrame(dataset["train"])

categories = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

# Select 2,500 records from each category
balanced_data = []

for label, category in categories.items():
    category_df = df[df["label"] == label]

    sampled = category_df.sample(
        n=2500,
        random_state=42
    )

    balanced_data.append(sampled)

# Combine and shuffle all records
final_df = pd.concat(balanced_data, ignore_index=True)
final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Add document IDs and category names
final_df["category"] = final_df["label"].map(categories)
final_df["document_id"] = [
    f"DOC_{i+1:05d}" for i in range(len(final_df))
]

final_df = final_df[
    ["document_id", "text", "category", "label"]
]

# Save dataset
os.makedirs("data/raw", exist_ok=True)

final_df.to_csv(
    "data/raw/ag_news_10000.csv",
    index=False
)

print("\nDataset downloaded successfully!")
print("Total documents:", len(final_df))
print("\nCategory distribution:")
print(final_df["category"].value_counts())
print("\nSaved to data/raw/ag_news_10000.csv")
