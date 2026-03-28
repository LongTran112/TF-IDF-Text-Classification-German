from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CEFR_LEVELS: tuple[str, ...] = ("A1", "A2", "B1", "B2", "C1", "C2")


def load_cefr_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, encoding="utf-8")
    elif suffix in (".tsv", ".txt"):
        df = pd.read_csv(path, sep="\t", encoding="utf-8")
    elif suffix == ".jsonl":
        rows = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        df = pd.DataFrame(rows)
    else:
        raise ValueError(f"Unsupported format: {suffix} (use .csv, .tsv, or .jsonl)")

    required = {"text", "cefr"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["cefr"] = df["cefr"].astype(str).str.strip().str.upper()
    df = df[df["text"].astype(bool)]

    invalid = sorted(set(df["cefr"]) - set(CEFR_LEVELS))
    if invalid:
        raise ValueError(f"Invalid cefr labels: {invalid}. Expected: {list(CEFR_LEVELS)}")

    counts = df["cefr"].value_counts()
    if (counts < 2).any():
        bad = counts[counts < 2].index.tolist()
        raise ValueError(
            f"Each CEFR level needs at least 2 samples for stratified split; too few for: {bad}"
        )

    return df.reset_index(drop=True)


def stratified_train_test(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx_train, idx_test = train_test_split(
        df.index,
        test_size=test_size,
        random_state=random_state,
        stratify=df["cefr"],
    )
    return df.loc[idx_train].reset_index(drop=True), df.loc[idx_test].reset_index(drop=True)
