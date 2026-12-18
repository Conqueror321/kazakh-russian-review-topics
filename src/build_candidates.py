"""Select reviews from public datasets as candidates for the training set."""

import re
from pathlib import Path

import pandas as pd

from check_test import FORBIDDEN, normalize

SEED = 42
PER_TOPIC = 80  # Russian reviews per complaint topic
POSITIVE = 70  # Russian positive reviews
MIN_LENGTH, MAX_LENGTH = 10, 300  # characters

# Complaint topics are rare, so a plain random sample would contain few of them.
# Keywords only find candidates. The label is decided later by reading the text.
KEYWORDS = {
    "price": r"дорог|цен[аыу]|дешевл|не стоит",
    "wrong_item": r"не тот|не та |не то |друг(?:ой|ого|ую)|вместо|подделк|не соответств",
    "delivery": r"достав|не приш[её]?л|не дош[её]?л|посылк|почт",
    "quality": r"качеств|брак|слома|порва|нитк|швы|запах|воня",
}
# The first batch had under 20 price complaints, so a second batch targets them.
PRICE_EXTRA = 130
PRICE_EXTRA_PATTERN = r"завышен|дорого|переплат|дешевле|не стоит (?:своих|таких|этих)"
# Kazakh keywords with the number of reviews to select. Many authors type without
# Kazakh letters, so both spellings are listed.
KAZAKH_KEYWORDS = {
    "delivery": (r"жеткіз|жеткиз|достав|кешік|кешик|курьер|келмеді|келмеди|келген жо[қк]|күттім|куттим", 85),
    "price": (r"[қк]ымбат|[қк]ымбад|арзан|ба[ғг]асы|дорог|а[қк]шасына", 85),
    "wrong_item": (r"бас[қк]а|орнына|оригинал|подделк|т[үу]сі|размер|с[әа]йкес", 60),
    "quality": (r"сапасы|сапасыз|сынып|сын[ғг]ан|жыртыл|б[ұу]зыл|істемей|иіс|брак", 50),
}
KAZAKH_POSITIVE = 40
# Most reviews that mention delivery praise it, so one more batch looks for delays.
DELAY_EXTRA = 80
DELAY_PATTERN = r"кешік|кешиг|кешик|кеш (?:кел|жет|әк)|(?:ұзақ|узак).*(?:жет|кел|күт|кут)|[әа]лі келме|келген жо[қк]|жеткізбе"
KAZAKH_LETTERS = r"[әғқңөұүһі]"


def clean_kaspi(text):
    """Remove text that the Kaspi site adds around the review."""
    text = re.sub(r"\d+\s*человек\(а\) посчитал\(и\) отзыв полезным", " ", text)
    text = re.sub(r"(?:Достоинства|Недостатки|Комментарий):", " ", text)
    return " ".join(text.split())


def read_russian():
    df = pd.read_json("data/raw/ru_reviews_train.jsonl", lines=True)
    df["text"] = df["text"].str.split().str.join(" ")
    df = df[df["text"].str.len().between(MIN_LENGTH, MAX_LENGTH)]
    return df.assign(source="ru-reviews-classification")


def load_russian():
    df = read_russian()
    positive = df["label_text"] == "positive"
    parts = [df[positive].sample(POSITIVE, random_state=SEED)]
    rest = df[~positive]
    for pattern in KEYWORDS.values():
        found = rest[rest["text"].str.lower().str.contains(pattern)]
        part = found.sample(PER_TOPIC, random_state=SEED)
        rest = rest.drop(part.index)  # a review is selected only once
        parts.append(part)
    return pd.concat(parts)


def load_price_extra(used_texts):
    """More price candidates, without reviews that are already selected."""
    df = read_russian()
    df = df[(df["label_text"] != "positive") & ~df["text"].isin(used_texts)]
    df = df[df["text"].str.lower().str.contains(PRICE_EXTRA_PATTERN)]
    return df.sample(PRICE_EXTRA, random_state=SEED)


def load_kaspi():
    df = pd.read_csv("data/raw/kaspi_reviews1.csv").dropna(subset=["Пікір"])
    df["text"] = df["Пікір"].map(clean_kaspi)
    df = df[df["text"].str.len().between(MIN_LENGTH, MAX_LENGTH)]
    # Keep every review with Kazakh letters, and Russian ones with a low rating.
    has_kazakh = df["text"].str.contains(KAZAKH_LETTERS, case=False)
    return df[has_kazakh | (df["Баға"] <= 3)].assign(source="kaspi_reviews1")


def read_kazsandra(used_texts):
    """Marketplace reviews from KazSAnDRA. Other domains are not about products."""
    df = pd.read_csv("data/raw/kazsandra_full.csv").dropna(subset=["text"])
    # Line breaks are stored in this file as the two characters "\\n".
    df["text"] = df["text"].str.replace("\\n", " ", regex=False).map(clean_kaspi)
    df = df[(df["domain"] == "market") & ~df["text"].isin(used_texts)]
    df = df[df["text"].str.len().between(MIN_LENGTH, MAX_LENGTH)]
    return df.assign(source="kazsandra")


def load_kazsandra(used_texts):
    df = read_kazsandra(used_texts)
    parts = [df[df["label"] == 5].sample(KAZAKH_POSITIVE, random_state=SEED)]
    rest = df[df["label"] <= 3]
    for pattern, size in KAZAKH_KEYWORDS.values():
        found = rest[rest["text"].str.lower().str.contains(pattern)]
        part = found.sample(size, random_state=SEED)
        rest = rest.drop(part.index)
        parts.append(part)
    return pd.concat(parts).sample(frac=1, random_state=SEED)


def load_delay_extra(used_texts):
    """More Kazakh reviews about late delivery."""
    df = read_kazsandra(used_texts)
    found = df[(df["label"] <= 4) & df["text"].str.lower().str.contains(DELAY_PATTERN)]
    return found.sample(min(DELAY_EXTRA, len(found)), random_state=SEED)


def remove_unusable(df):
    """Drop duplicates and reviews with personal data."""
    df = df[~df["text"].map(normalize).duplicated()]
    for pattern in FORBIDDEN.values():
        df = df[~df["text"].str.contains(pattern, case=False)]
    return df


def main():
    df = remove_unusable(pd.concat([load_russian(), load_kaspi()]))
    # Shuffle so that the order does not hint at the topic while labeling.
    df = df.sample(frac=1, random_state=SEED)
    df = remove_unusable(pd.concat([df, load_price_extra(df["text"])]))
    df = remove_unusable(pd.concat([df, load_kazsandra(df["text"])]))
    df = remove_unusable(pd.concat([df, load_delay_extra(df["text"])]))
    df["id"] = [f"c{number:04d}" for number in range(1, len(df) + 1)]
    Path("data/train").mkdir(exist_ok=True)
    df[["id", "source", "text"]].to_csv("data/train/candidates.csv", index=False)
    print(df["source"].value_counts())


if __name__ == "__main__":
    main()
