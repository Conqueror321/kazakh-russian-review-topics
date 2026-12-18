"""Split the labeled reviews into training and validation sets."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from check_test import normalize
from common import LABELS, TEST_FILE

SEED = 42
VAL_SHARE = 0.15
SIMILAR = 0.8  # share of common words that makes two reviews near-duplicates


def similarity(a, b):
    """Jaccard similarity: common words divided by all words of the two reviews."""
    return len(a & b) / len(a | b)


def near_duplicates(left, right):
    """Pairs of ids from two tables whose texts are almost the same."""
    words = [(i, set(normalize(text).split())) for i, text in zip(right["id"], right["text"])]
    pairs = []
    for i, text in zip(left["id"], left["text"]):
        own = set(normalize(text).split())
        pairs += [(i, j) for j, other in words if own | other and similarity(own, other) >= SIMILAR]
    return pairs


def main():
    df = pd.read_excel("data/train/train_review.xlsx", dtype=str).rename(columns={"target": "label"})
    print(f"Not checked by the author yet: {(df['checked'] != 'yes').sum()} of {len(df)}")
    df = df[df["label"] != "exclude"][["id", "text", "lang", "label"]]
    assert df["label"].isin(LABELS).all(), "unknown label in the table"

    # stratify keeps the same share of every topic in both parts.
    train, val = train_test_split(
        df, test_size=VAL_SHARE, random_state=SEED, stratify=df["label"]
    )

    # A near-copy in both parts would be leakage, so it stays in validation only.
    copies = near_duplicates(train, val)
    train = train[~train["id"].isin([i for i, _ in copies])]
    print(f"Removed from training as near-copies of validation reviews: {copies}")

    if Path(TEST_FILE).exists():
        test = pd.read_csv(TEST_FILE)
        leaked = near_duplicates(test, pd.concat([train, val]))
        assert not leaked, f"test reviews also in training or validation: {leaked}"

    train.to_csv("data/train/train.csv", index=False)
    val.to_csv("data/train/val.csv", index=False)
    print(pd.DataFrame({"train": train["label"].value_counts(), "val": val["label"].value_counts()}))
    print(pd.DataFrame({"train": train["lang"].value_counts(), "val": val["lang"].value_counts()}))


if __name__ == "__main__":
    main()
