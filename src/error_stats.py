"""Compute the numbers used in the error analysis from saved predictions and data."""

import pandas as pd

from common import LABELS
from lstm import UNK, WordTokenizer
from metrics import read_predictions

# Delivery complaints in the test set about items that were broken, spilled, wet or
# crushed on the way. Chosen by reading all 30 delivery reviews.
DAMAGED = ["t062", "t065", "t070", "t072", "t073", "t074", "t075", "t080", "t081",
           "t110", "t126", "t127", "t146", "t156", "t162", "t163", "t164"]
# Words used to look for the same problem in the training reviews.
DAMAGE_WORDS = (r"сын[ығ]|разби|төгіл|вытек|ашылып|ашық|мыжыл|майыс|помят|намок|подта|"
                r"жыртыл|неопрят")


def share_found(seeds, ids):
    """Share of these reviews with the right topic, averaged over seeds."""
    correct = [(df["predicted"] == df["label"])[df["id"].isin(ids)].mean() for df in seeds.values()]
    return sum(correct) / len(correct)


def share_unknown(df, tokenizer):
    """Share of words that are not in the LSTM vocabulary."""
    ids, mask = tokenizer(df["text"].tolist())
    return (ids == UNK).sum().item() / mask.sum().item()


def main():
    runs = read_predictions("results/test_predictions")
    train, val = pd.read_csv("data/train/train.csv"), pd.read_csv("data/train/val.csv")
    test = pd.read_csv("data/test/test.csv")

    delivery = test[test["label"] == "delivery"]
    other = delivery[~delivery["id"].isin(DAMAGED)]
    assert set(DAMAGED) <= set(delivery["id"])
    late = train[train["label"] == "delivery"]["text"].str.lower()
    print(f"Delivery complaints about damage: test {len(DAMAGED)} of {len(delivery)}, "
          f"training {late.str.contains(DAMAGE_WORDS).sum()} of {len(late)} (keyword search)")
    for model in ("lstm", "distilbert"):
        seeds = runs[model]
        wrong = sum((df["predicted"] != df["label"]).astype(int) for df in seeds.values())
        print(f"{model}: finds {share_found(seeds, DAMAGED):.0%} of damage complaints and "
              f"{share_found(seeds, other['id']):.0%} of other delivery complaints; "
              f"{(wrong == len(seeds)).sum()} reviews wrong for every seed")

    shares = pd.DataFrame({"training": train["label"].value_counts(normalize=True),
                           "test": test["label"].value_counts(normalize=True)}).loc[LABELS]
    print("\nShare of each topic\n" + shares.round(2).to_string())

    tokenizer = WordTokenizer(train["text"])
    unknown = pd.DataFrame({name: {lang: share_unknown(df[df["lang"] == lang], tokenizer)
                                   for lang in ("kk", "ru", "mixed")}
                            for name, df in (("validation", val), ("test", test))})
    print("\nShare of words unknown to the LSTM\n" + unknown.round(2).to_string())


if __name__ == "__main__":
    main()
