"""Compute every reported number from the saved test predictions, without a model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from common import LABELS


def macro_f1(df):
    """Average F1 of the topics, so a rare topic counts as much as a common one."""
    return f1_score(df["label"], df["predicted"], labels=LABELS, average="macro", zero_division=0)


def read_predictions(folder):
    """Return {model: {seed: table}} for files named <model>_seed<seed>_<time>.csv."""
    runs = {}
    for path in sorted(Path(folder).glob("*.csv")):
        model, seed = path.stem.split("_")[:2]
        seeds = runs.setdefault(model, {})
        assert seed not in seeds, f"two runs of {model} {seed}"
        seeds[seed] = pd.read_csv(path)
    return runs


def difference_interval(better, baseline, repeats=2000):
    """95% bootstrap interval for the difference in macro-F1, averaged over seeds.

    Test reviews are drawn again with replacement. Both models are scored on the
    same drawn reviews, so the interval shows how much the result depends on them.
    """
    random = np.random.default_rng(0)
    size = len(next(iter(better.values())))
    differences = []
    for _ in range(repeats):
        rows = random.integers(0, size, size)
        scores = [np.mean([macro_f1(df.iloc[rows]) for df in seeds.values()]) for seeds in (better, baseline)]
        differences.append(scores[0] - scores[1])
    return np.percentile(differences, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="results/test_predictions")
    args = parser.parse_args()
    runs = read_predictions(args.folder)

    rows, languages = [], []
    for model, seeds in runs.items():
        scores = pd.DataFrame(
            {"macro_f1": macro_f1(df), "accuracy": accuracy_score(df["label"], df["predicted"])}
            for df in seeds.values()
        )
        row = {"model": model, "seeds": len(seeds)}
        for name in scores:
            row[name] = scores[name].mean()
            row[f"{name}_std"] = scores[name].std()  # sample std, empty for a single seed
        rows.append(row)
        for lang in ("kk", "ru", "mixed"):
            parts = [df[df["lang"] == lang] for df in seeds.values()]
            values = pd.Series([macro_f1(part) for part in parts])
            languages.append({"model": model, "lang": lang, "reviews": len(parts[0]),
                              "macro_f1": values.mean(), "macro_f1_std": values.std()})

    print(pd.DataFrame(rows).round(3).to_string(index=False))
    low, high = difference_interval(runs["distilbert"], runs["lstm"])
    print(f"\nDistilBERT minus LSTM, 95% interval for macro-F1: {low:.3f} to {high:.3f}")
    print("\nBy language")
    print(pd.DataFrame(languages).round(3).to_string(index=False))
    for model, seeds in runs.items():
        df = pd.concat(seeds.values())
        print(f"\n{model}: all seeds together")
        print(classification_report(df["label"], df["predicted"], labels=LABELS, digits=3, zero_division=0))
        matrix = confusion_matrix(df["label"], df["predicted"], labels=LABELS)
        print(pd.DataFrame(matrix, index=LABELS, columns=LABELS).rename_axis("true / predicted"))


if __name__ == "__main__":
    main()
