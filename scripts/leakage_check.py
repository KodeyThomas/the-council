"""M2: how much do the schools differ by vocabulary alone?

Run:  uv run python scripts/leakage_check.py
Needs: data/processed/council_{train,test}.jsonl (scripts/prepare_synth_ethics.py)

Trains a bag-of-words classifier to predict the school from the answer text, lists each school's
most telling words, then removes the top-N words per school and retrains. If accuracy stays high
after removal, the schools differ by more than a few keywords. Writes reports/leakage.md.
"""

import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
REPORT = ROOT / "reports" / "leakage.md"
TOP_SHOWN = 15
REMOVE_N = (0, 10, 25, 50, 100)  # words removed per school


def fit(train_text, train_y):
    vec = TfidfVectorizer(min_df=3, sublinear_tf=True)  # unigrams, so removal is well defined
    clf = LogisticRegression(max_iter=3000)
    clf.fit(vec.fit_transform(train_text), train_y)
    return vec, clf


def accuracy(vec, clf, text, y) -> float:
    return float((clf.predict(vec.transform(text)) == y).mean())


def top_words(vec, clf, n: int) -> dict[str, list[str]]:
    vocab = vec.get_feature_names_out()
    return {c: [vocab[i] for i in clf.coef_[k].argsort()[::-1][:n]] for k, c in enumerate(clf.classes_)}


def strip(text: pd.Series, words: set[str]) -> pd.Series:
    if not words:
        return text
    rx = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(words))) + r")\b", re.I)
    return text.str.replace(rx, " ", regex=True)


def markdown_table(df: pd.DataFrame) -> list[str]:
    head = "| | " + " | ".join(df.columns) + " |"
    rule = "|---" * (len(df.columns) + 1) + "|"
    return [head, rule, *[f"| {i} | " + " | ".join(f"{v}%" for v in row) + " |" for i, row in zip(df.index, df.values)]]


def main() -> None:
    train = pd.read_json(DATA / "council_train.jsonl", lines=True)
    test = pd.read_json(DATA / "council_test.jsonl", lines=True)

    vec, clf = fit(train.answer, train.school)
    shown = top_words(vec, clf, TOP_SHOWN)
    ranked = top_words(vec, clf, max(REMOVE_N))
    # Share of answers containing each school's top-5 words, per school: how formulaic the vocabulary is.
    counter = CountVectorizer(vocabulary=sorted({w for ws in shown.values() for w in ws[:5]}), binary=True)
    present = pd.DataFrame(counter.transform(train.answer).toarray(), columns=counter.get_feature_names_out()).groupby(train.school.values).mean()

    rows = []
    for n in REMOVE_N:
        removed = {w for ws in ranked.values() for w in ws[:n]}
        v, c = fit(strip(train.answer, removed), train.school)
        rows.append((n, len(removed), accuracy(v, c, strip(test.answer, removed), test.school)))
        print(f"remove top {n:3d}/school ({len(removed):3d} words): test accuracy {rows[-1][2]:.3f}")

    lines = [
        "# Keyword leakage check (M2)",
        "",
        f"Bag-of-words logistic regression predicting the school from the answer. Train {len(train):,} answers, test {len(test):,}. Chance = 20%.",
        "",
        "## Accuracy after removing each school's top words",
        "| Removed per school | Words removed | Test accuracy |",
        "|---|---|---|",
        *[f"| {n} | {k} | {a:.1%} |" for n, k, a in rows],
        "",
        "## Most telling words per school",
        "| School | Top words |",
        "|---|---|",
        *[f"| {c} | {', '.join(ws)} |" for c, ws in shown.items()],
        "",
        "## How often each school's top-5 words appear (share of answers, by school)",
        "Rows: the school that wrote the answer. Columns: words.",
        "",
        *markdown_table((present * 100).round(0).astype(int)),
        "",
    ]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines))
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
