"""Run trained models on the test set and save every prediction.

This is done once, at the end. The numbers are then computed by metrics.py.
Example: python src/evaluate.py results/models/lstm_seed1_*.pt
"""

import argparse
from pathlib import Path

import pandas as pd

from common import LABELS, TEST_FILE, check_test_is_pushed
from predict import load_model, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/test_predictions"))
    args = parser.parse_args()
    check_test_is_pushed()
    args.out.mkdir(parents=True, exist_ok=True)

    for path in args.models:
        target = args.out / f"{path.stem}.csv"
        if target.exists():
            print(f"{path.stem}: already evaluated, skipped")
            continue
        df = pd.read_csv(TEST_FILE)
        probabilities = predict(df["text"].tolist(), *load_model(path))
        df["predicted"] = [LABELS[i] for i in probabilities.argmax(dim=1)]
        df[LABELS] = probabilities.numpy().round(4)
        df.to_csv(target, index=False)
        print(f"Saved {target}")


if __name__ == "__main__":
    main()
