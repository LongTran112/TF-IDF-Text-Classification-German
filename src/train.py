from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .dataset import CEFR_LEVELS, load_cefr_dataset, stratified_train_test
from .german_stopwords import GERMAN_STOP_WORDS as GERMAN_STOP


def build_nb_pipeline(
    *,
    ngram_range: tuple[int, int] = (1, 2),
    max_features: int | None = 10_000,
    min_df: int = 1,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
    use_stop_words: bool = True,
) -> Pipeline:
    stop = list(GERMAN_STOP) if use_stop_words else None
    tfidf = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b\w\w+\b",
        lowercase=True,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        stop_words=stop,
    )
    clf = MultinomialNB(alpha=0.1)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def build_svm_pipeline(
    *,
    ngram_range: tuple[int, int] = (1, 2),
    max_features: int | None = 10_000,
    min_df: int = 1,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
    use_stop_words: bool = True,
    C: float = 1.0,
) -> Pipeline:
    stop = list(GERMAN_STOP) if use_stop_words else None
    tfidf = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b\w\w+\b",
        lowercase=True,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        stop_words=stop,
    )
    clf = LinearSVC(C=C, class_weight="balanced", max_iter=10_000, dual="auto")
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def ordered_labels(y) -> list[str]:
    present = set(np.asarray(y))
    return [lab for lab in CEFR_LEVELS if lab in present]


def print_confusion_matrix(y_true, y_pred, labels: list[str]) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    header = " " * 4 + " ".join(f"{lab:>4}" for lab in labels)
    print(header)
    for i, row in enumerate(cm):
        print(f"{labels[i]:>3} " + " ".join(f"{v:>4}" for v in row))


def run_cv(pipeline: Pipeline, X, y, *, cv_splits: int, random_state: int) -> None:
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=skf,
        scoring="f1_macro",
        n_jobs=-1,
    )
    print(f"Stratified {cv_splits}-fold CV macro-F1: {scores.mean():.4f} (+/- {scores.std():.4f})")


def train_and_eval(
    name: str,
    pipeline: Pipeline,
    X_train,
    y_train,
    X_test,
    y_test,
    labels: list[str],
) -> None:
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro", labels=labels, zero_division=0)
    micro_f1 = f1_score(y_test, pred, average="micro", labels=labels, zero_division=0)
    print(f"\n=== {name} — hold-out ===")
    print(f"accuracy: {acc:.4f}  macro-F1: {macro_f1:.4f}  micro-F1: {micro_f1:.4f}")
    print(classification_report(y_test, pred, labels=labels, zero_division=0))
    print("confusion_matrix (rows=true, cols=pred):")
    print_confusion_matrix(y_test, pred, labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF + NB/SVM CEFR classifiers.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/demo_cefr.csv"),
        help="CSV/TSV with columns text, cefr[, source]",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--model",
        choices=("all", "nb", "svm"),
        default="all",
        help="Which pipeline to train and save",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("models"),
        help="Directory for joblib artifacts",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Stratified K-fold CV folds (0 to skip)",
    )
    parser.add_argument("--svm-C", type=float, default=1.0, dest="svm_c")
    parser.add_argument("--max-features", type=int, default=10_000)
    parser.add_argument("--no-stop-words", action="store_true")
    args = parser.parse_args()

    df = load_cefr_dataset(args.data)
    labels = ordered_labels(df["cefr"].tolist())
    train_df, test_df = stratified_train_test(
        df, test_size=args.test_size, random_state=args.random_state
    )
    X_train, y_train = train_df["text"], train_df["cefr"]
    X_test, y_test = test_df["text"], test_df["cefr"]

    use_stop = not args.no_stop_words
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pipelines: dict[str, Pipeline] = {}
    if args.model in ("all", "nb"):
        pipelines["nb"] = build_nb_pipeline(
            max_features=args.max_features,
            use_stop_words=use_stop,
        )
    if args.model in ("all", "svm"):
        pipelines["svm"] = build_svm_pipeline(
            C=args.svm_c,
            max_features=args.max_features,
            use_stop_words=use_stop,
        )

    for key, pipe in pipelines.items():
        if args.cv > 1:
            run_cv(pipe, X_train, y_train, cv_splits=args.cv, random_state=args.random_state)
        train_and_eval(key.upper(), pipe, X_train, y_train, X_test, y_test, labels)
        out_path = args.out_dir / f"pipeline_{key}.joblib"
        joblib.dump(pipe, out_path)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
