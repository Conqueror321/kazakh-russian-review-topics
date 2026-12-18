"""Check the hand-labeled test table and export it to data/test/test.csv."""

import re
import sys

import pandas as pd

LABELS = ["delivery", "quality", "wrong_item", "price", "positive"]
LANGS = ["kk", "ru", "mixed"]
REQUIRED = ["id", "collected_at", "source_url", "text_raw", "text", "lang", "label"]
TRAIN_CANDIDATES = "data/train/candidates.csv"
MIN_REVIEWS = 100  # minimum from the assignment
MIN_PER_LANG = 20  # below this the assignment does not allow quoting a score

# Text that must not reach the public file.
FORBIDDEN = {
    "email": r"\S+@\S+\.\w+",
    "phone, order or card number": r"\d(?:[\s()\-]*\d){8,}",
    "Kaspi interface text": r"посчитал\(и\)|(?:Достоинства|Недостатки|Комментарий):",
}


def normalize(text):
    """Lowercase and keep only letters and digits, so near-identical copies match."""
    return " ".join(re.findall(r"\w+", text.lower()))


def find_errors(df):
    errors = []
    for row in df.to_dict("records"):
        name = f"id {row['id'] or '?'}"
        for column in REQUIRED:
            if not row[column]:
                errors.append(f"{name}: '{column}' is empty")
        if row["label"] and row["label"] not in LABELS + ["exclude"]:
            errors.append(f"{name}: unknown label '{row['label']}'")
        if row["lang"] and row["lang"] not in LANGS:
            errors.append(f"{name}: unknown language '{row['lang']}'")
        for what, pattern in FORBIDDEN.items():
            if re.search(pattern, row["text"], re.IGNORECASE):
                errors.append(f"{name}: 'text' contains {what}")

    for column, values in {"id": df["id"], "text": df["text"].map(normalize)}.items():
        repeated = df["id"][(values != "") & values.duplicated(keep=False)]
        if len(repeated):
            errors.append(f"duplicate {column}: ids {', '.join(repeated)}")

    train_texts = set(pd.read_csv(TRAIN_CANDIDATES)["text"].map(normalize))
    leaked = df["id"][df["text"].map(normalize).isin(train_texts)]
    if len(leaked):
        errors.append(f"also in the training data: ids {', '.join(leaked)}")
    return errors


def main(source="data/private/test_collect_balanced.xlsx", target="data/test/test.csv"):
    df = pd.read_excel(source, sheet_name="reviews", dtype=str).fillna("")
    df = df.apply(lambda column: column.str.strip())
    df = df[(df["text_raw"] != "") | (df["text"] != "")]  # skip rows not filled in yet
    if df.empty:
        sys.exit("The table is empty: no reviews yet.")

    kept = df[df["label"] != "exclude"]
    print(f"Collected: {len(df)}, excluded: {len(df) - len(kept)}, kept: {len(kept)}\n")
    print(pd.crosstab(kept["label"], kept["lang"], margins=True), "\n")

    errors = find_errors(df)
    if len(kept) < MIN_REVIEWS:
        errors.append(f"only {len(kept)} reviews, at least {MIN_REVIEWS} needed")
    for lang in LANGS:
        count = (kept["lang"] == lang).sum()
        if count < MIN_PER_LANG:
            print(f"Note: only {count} reviews in '{lang}', so no separate score for this group")

    if errors:
        print("Not exported. To fix:")
        print("\n".join(f"- {error}" for error in errors))
        sys.exit(1)

    kept[["id", "text", "lang", "label"]].to_csv(target, index=False)
    print(f"Saved {len(kept)} reviews to {target}")


if __name__ == "__main__":
    main(*sys.argv[1:])
