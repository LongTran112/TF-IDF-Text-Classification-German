# Data layout

## Processed format (`data/processed/`)

Tabular files (CSV or TSV) or **JSONL** (one JSON object per line) with UTF-8 encoding. For CSV/TSV, use a header row:

| Column | Required | Description |
|--------|----------|-------------|
| `text` | yes | Full document or paragraph in German |
| `cefr` | yes | One of: `A1`, `A2`, `B1`, `B2`, `C1`, `C2` |
| `source` | recommended | Provenance: URL, corpus ID, or `demo` / `synthetic` |

Additional columns are ignored by the training scripts.

## Raw data (`data/raw/`)

Place downloads, exports, or scraped JSONL here. Keep a short note in this file or in a per-source manifest: **license**, **URL**, **date retrieved**, and how labels were assigned.

## Suggested external sources (verify license before use)

- **Learner / graded corpora:** search for “German CEFR corpus”, “FLE corpus”, or readability shared tasks; many are academic-only with citation requirements.
- **Teaching materials:** publishers that tag readers by level (often not redistributable—use for personal experiments only).
- **Leichte Sprache:** not a CEFR level; if used as a proxy, document the mapping explicitly.

## Bundled demo set

[`processed/demo_cefr.csv`](processed/demo_cefr.csv) is a **small synthetic-style** sample so you can run `train` and `predict` immediately. Replace or extend it with a larger, real corpus for meaningful accuracy.
