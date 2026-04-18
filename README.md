# CEFR German reading level analyzer

Multiclass text classification: German documents → CEFR labels (**A1**–**C2**) using **TF-IDF** + **Multinomial Naive Bayes** or **linear SVM** (`scikit-learn` pipelines).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

- **Format:** CSV/TSV/JSONL with columns `text`, `cefr` (and optional `source`). See [data/README.md](data/README.md).
- **Demo corpus:** [data/processed/demo_cefr.csv](data/processed/demo_cefr.csv) (small; replace with a larger dataset for real use).

## Train

From the project root:

```bash
python -m src.train --data data/processed/demo_cefr.csv --cv 5 --out-dir models
```

Options:

- `--model all|nb|svm` — train one or both pipelines
- `--no-stop-words` — disable German stop-word filtering
- `--svm-C` — regularization for `LinearSVC`
- `--cv 0` — skip cross-validation

Artifacts: `models/pipeline_nb.joblib`, `models/pipeline_svm.joblib`.

## Predict

```bash
python -m src.predict --model models/pipeline_svm.joblib --file examples/sample_article.txt --top-features 10
python -m src.predict --model models/pipeline_nb.joblib --top-features 15 <<'EOF'
Ich heiße Anna. Ich komme aus Berlin.
EOF
```

If you pass `--file`, the path must exist; otherwise omit `--file` and pipe or type text on stdin.

## Optional scraping

Template fetcher (rate-limited, JSONL output). **Only use on sites you may automate**; respect `robots.txt` and terms of service.

```bash
python -m src.scrape.template https://example.com/page --cefr B1 --out data/raw/scraped.jsonl
```

Convert or train directly: `python -m src.train --data data/raw/scraped.jsonl` once the JSONL has `text` and `cefr`.

## Layout

| Path | Role |
|------|------|
| [src/dataset.py](src/dataset.py) | Load CSV/TSV/JSONL, stratified split |
| [src/train.py](src/train.py) | Pipelines, CV, metrics, confusion matrix, `joblib` export |
| [src/predict.py](src/predict.py) | CLI inference + optional top features |
| [src/german_stopwords.py](src/german_stopwords.py) | German stop list for TF-IDF |
| [src/scrape/template.py](src/scrape/template.py) | Example scraper with delay + provenance |
# TF-IDF-Text-Classification-German
