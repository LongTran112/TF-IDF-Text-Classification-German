from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline


def read_text(path: Path | None) -> str:
    if path is not None:
        return path.read_text(encoding="utf-8").strip()
    return sys.stdin.read().strip()


def top_features_nb(
    pipeline: Pipeline,
    predicted: str,
    *,
    k: int,
) -> list[tuple[str, float]]:
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    names = np.array(tfidf.get_feature_names_out())
    idx = list(clf.classes_).index(predicted)
    weights = clf.feature_log_prob_[idx]
    order = np.argsort(weights)[::-1][:k]
    return [(names[i], float(weights[i])) for i in order]


def top_features_svm(
    pipeline: Pipeline,
    predicted: str,
    *,
    k: int,
) -> list[tuple[str, float]]:
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    names = np.array(tfidf.get_feature_names_out())
    idx = list(clf.classes_).index(predicted)
    weights = clf.coef_[idx]
    order = np.argsort(weights)[::-1][:k]
    return [(names[i], float(weights[i])) for i in order]


def confidence_nb(pipeline: Pipeline, X) -> tuple[float, np.ndarray]:
    clf = pipeline.named_steps["clf"]
    proba = pipeline.predict_proba(X)[0]
    classes = clf.classes_
    i = int(np.argmax(proba))
    return float(proba[i]), classes


def confidence_svm(pipeline: Pipeline, X) -> tuple[float, np.ndarray]:
    clf = pipeline.named_steps["clf"]
    scores = pipeline.decision_function(X)[0]
    # Map to non-negative "strength" via softmax for readability
    ex = np.exp(scores - np.max(scores))
    soft = ex / ex.sum()
    i = int(np.argmax(soft))
    return float(soft[i]), clf.classes_


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict CEFR level for German text.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/pipeline_svm.joblib"),
        help="Trained sklearn Pipeline (joblib)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--file", type=Path, help="Input text file (UTF-8)")
    group.add_argument(
        "--stdin",
        action="store_true",
        help="Read text from standard input",
    )
    parser.add_argument(
        "--top-features",
        type=int,
        default=0,
        metavar="K",
        help="Show top K indicative n-grams for the predicted class",
    )
    args = parser.parse_args()

    if args.stdin or args.file is None:
        text_path = None
    else:
        text_path = args.file

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")

    if text_path is not None and not text_path.is_file():
        parser.error(
            f"Input file not found: {text_path}. "
            "Use an existing path (see examples/sample_article.txt), or omit --file and pipe text from stdin."
        )

    text = read_text(text_path)
    if not text:
        print("No input text.", file=sys.stderr)
        sys.exit(1)

    pipeline: Pipeline = joblib.load(args.model)
    X = np.array([text])
    pred = pipeline.predict(X)[0]
    print(f"predicted_cefr: {pred}")

    clf = pipeline.named_steps["clf"]
    kind = clf.__class__.__name__.lower()
    if "multinomialnb" in kind:
        conf, _ = confidence_nb(pipeline, X)
        print(f"confidence (NB max P): {conf:.4f}")
    elif "linearsvc" in kind or "svc" in kind:
        conf, _ = confidence_svm(pipeline, X)
        print(f"confidence (softmax on margins): {conf:.4f}")

    if args.top_features > 0:
        if "multinomialnb" in kind:
            feats = top_features_nb(pipeline, pred, k=args.top_features)
            label = "log P(feature|class)"
        elif "linearsvc" in kind or "svc" in kind:
            feats = top_features_svm(pipeline, pred, k=args.top_features)
            label = "SVM weight"
        else:
            print("Top features not implemented for this classifier.", file=sys.stderr)
            sys.exit(0)
        print(f"\ntop_{args.top_features}_features ({label}):")
        for name, w in feats:
            print(f"  {name!r}\t{w:.4f}")


if __name__ == "__main__":
    main()
