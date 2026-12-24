"""Download every external dataset the project uses into data/raw/.

Run:  uv run python scripts/download.py [name ...]
With no names, downloads everything. Files already present are skipped.
"""

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

# name -> (repo id, revision, [files in the repo])
DATASETS = {
    # Founding-school answers (Apache 2.0). Parquet conversion branch, so no loading script is needed.
    "synth-ethics": (
        "PleIAs/synth-ethics",
        "refs/convert/parquet",
        ["cards/train/0000.parquet", "sft/train/0000.parquet", "sft/test/0000.parquet"],
    ),
    # Stage-0 plain-language pre-training (MIT per card; human-sourced text).
    "babylm": (
        "BabyLM-community/BabyLM-2026-Strict",
        "main",
        [
            "bnc_spoken.train.txt",
            "childes.train.txt",
            "gutenberg.train.txt",
            "open_subtitles.train.txt",
            "simple_wiki.train.txt",
            "switchboard.train.txt",
        ],
    ),
    # Question sets: out-of-distribution tests and future newcomer prompts. Never trained on as answers.
    "moral-stories": ("demelin/moral_stories", "main", ["data/moral_stories_full.jsonl"]),  # MIT
    "daily-dilemmas": ("kellycyy/daily_dilemmas", "main", ["dilemma_to_action_to_values_aggregated.csv"]),  # CC BY 4.0
    "moralchoice": (  # CC BY 4.0
        "ninoscherrer/moralchoice",
        "main",
        ["scenarios/moralchoice_low_ambiguity.csv", "scenarios/moralchoice_high_ambiguity.csv"],
    ),
    "fragility": ("ucberkeley-dlab/fragility-moral-judgment-llms", "main", ["dilemmas/train.parquet"]),  # CC BY 4.0
}


def download(name: str) -> None:
    repo, revision, files = DATASETS[name]
    target = RAW / name
    for file in files:
        path = hf_hub_download(repo, file, repo_type="dataset", revision=revision, local_dir=target)
        print(f"{name}: {Path(path).relative_to(RAW.parent.parent)}")


if __name__ == "__main__":
    names = sys.argv[1:] or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        sys.exit(f"unknown dataset(s): {', '.join(unknown)}; choose from {', '.join(DATASETS)}")
    for n in names:
        download(n)
