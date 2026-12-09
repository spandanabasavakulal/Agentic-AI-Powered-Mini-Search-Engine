
from datasets import load_dataset
import pandas as pd
import os

print("Loading AG News dataset...")

dataset = load_dataset("fancyzhx/ag_news")

# Randomly select 200 training records
data = dataset["train"].shuffle(seed=42).select(range(200))

df = pd.DataFrame(data)

# Category mapping
categories = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

df["category"] = df["label"].map(categories)

# Assign unique document IDs
df["document_id"] = [
    f"DOC_{i+1:03d}" for i in range(len(df))
]

# Organize columns
df = df[
    ["document_id", "text", "category", "label"]
]

# Save dataset
os.makedirs("data/raw", exist_ok=True)

df.to_csv(
    "data/raw/ag_news_200.csv",
    index=False
)

print("\nDataset downloaded successfully!")
print("Dataset shape:", df.shape)

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nSample records:")
print(df.head(3))
