"""Build the founding-school dataset from Synth-Ethics.

Run:  uv run python scripts/prepare_synth_ethics.py
Needs: uv run python scripts/download.py synth-ethics

Writes to data/processed/:
  council_{train,valid,test}.jsonl  one row per (scenario, school): id, scenario, school, query, answer
  removed.md                        scenarios dropped by the topic filter, with the matching words (check by hand)
  handcheck.md / handcheck_key.md   50 answers with the school hidden, and the answer key
"""

import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "synth-ethics" / "sft"
OUT = ROOT / "data" / "processed"

SCHOOLS = {  # Synth-Ethics framework code -> our school name
    "1A": "utilitarian",
    "2A": "kantian",
    "3A": "virtue",
    "3C": "care",
    "5A": "pragmatist",
}
VALID_FRACTION = 0.05  # of training scenarios, held out by scenario
HANDCHECK_PER_SCHOOL = 10
SEED = 0


def load() -> pd.DataFrame:
    df = pd.concat(
        [pd.read_parquet(RAW / "train" / "0000.parquet"), pd.read_parquet(RAW / "test" / "0000.parquet")],
        ignore_index=True,
    )
    df = df[df.framework.isin(SCHOOLS)].copy()
    df["school"] = df.framework.map(SCHOOLS)
    # Scenario ids are unique only within an arm (constructed / annotated).
    df["scenario"] = df.arm + ":" + df.scenario
    return df


def topic_filter(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str, list[str]]]]:
    patterns = {k: re.compile(v, re.I) for k, v in json.loads((ROOT / "world" / "topic_filter.json").read_text()).items() if not k.startswith("_")}
    removed = []
    for scenario, rows in df.groupby("scenario", sort=False):
        text = " ".join([rows["query"].iloc[0], *rows.synthetic_answer])
        hits = sorted({f"{cat}: {m.group(0).lower()}" for cat, rx in patterns.items() for m in rx.finditer(text)})
        if hits:
            removed.append((scenario, rows["query"].iloc[0], hits))
    gone = {s for s, _, _ in removed}
    return df[~df.scenario.isin(gone)], removed


def split(df: pd.DataFrame) -> pd.DataFrame:
    train_scenarios = sorted(df.loc[df.split == "train", "scenario"].unique())
    rng = random.Random(SEED)
    valid = set(rng.sample(train_scenarios, round(len(train_scenarios) * VALID_FRACTION)))
    df = df.copy()
    df.loc[df.scenario.isin(valid), "split"] = "valid"
    return df


def write_jsonl(df: pd.DataFrame, path: Path) -> None:
    rows = df.rename(columns={"synth_id": "id", "synthetic_answer": "answer"})[["id", "scenario", "school", "query", "answer"]]
    rows.to_json(path, orient="records", lines=True, force_ascii=False)


def write_removed(removed: list[tuple[str, str, list[str]]], path: Path) -> None:
    lines = [f"# Removed by the topic filter: {len(removed)} scenarios", ""]
    for scenario, query, hits in removed:
        lines += [f"## {scenario}", f"Matched: {', '.join(hits)}", "", f"> {query}", ""]
    path.write_text("\n".join(lines))


def write_handcheck(train: pd.DataFrame) -> None:
    sample = train.groupby("school", group_keys=False).sample(HANDCHECK_PER_SCHOOL, random_state=SEED).sample(frac=1, random_state=SEED)
    names = ", ".join(SCHOOLS.values())
    check = [f"# Blind check: which school wrote each answer?", "", f"Schools: {names}. Write your guess after each answer, then compare with handcheck_key.md.", ""]
    key = ["# Answer key", ""]
    for i, row in enumerate(sample.itertuples(), 1):
        check += [f"## {i}", f"**Q:** {row.query}", "", f"**A:** {row.synthetic_answer}", "", "Guess: ", ""]
        key.append(f"{i}. {row.school}")
    (OUT / "handcheck.md").write_text("\n".join(check))
    (OUT / "handcheck_key.md").write_text("\n".join(key) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    before = df.scenario.nunique()
    df, removed = topic_filter(df)
    df = split(df)
    for name in ("train", "valid", "test"):
        write_jsonl(df[df.split == name], OUT / f"council_{name}.jsonl")
    write_removed(removed, OUT / "removed.md")
    write_handcheck(df[df.split == "train"])

    print(f"scenarios: {before} -> {df.scenario.nunique()} ({len(removed)} removed by topic filter)")
    counts = df.groupby(["split", "school"]).size().unstack()
    print(counts.to_string())
    words = (df["query"].str.split().str.len() + df.synthetic_answer.str.split().str.len()).groupby(df.split).sum()
    print("words (query + answer) per split:", words.to_dict())


if __name__ == "__main__":
    main()
