"""
retrain.py
----------
Fast, safe (re)training of the production model: TF-IDF + LinearSVC.

Used by:
  * the website  (Model tab -> "Retrain model", and automatic self-repair when
                  the saved model cannot be loaded, e.g. after a scikit-learn upgrade)
  * the command line:   python src/retrain.py

Takes roughly 20-40 seconds. Does NOT need the original Resume.csv: it uses the
cleaned corpus in data/resumes_clean.parquet (or rebuilds it from data/Resume.csv
when only the CSV is present).
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

try:
    from .config import (CATEGORY_CENTROIDS_PATH, CLASSIFIER_PATH, LABEL_ENCODER_PATH,
                         METRICS_JSON, RANDOM_STATE, TEST_SIZE, TFIDF_PARAMS, VECTORIZER_PATH)
    from .dataset import build
except ImportError:
    from config import (CATEGORY_CENTROIDS_PATH, CLASSIFIER_PATH, LABEL_ENCODER_PATH,
                        METRICS_JSON, RANDOM_STATE, TEST_SIZE, TFIDF_PARAMS, VECTORIZER_PATH)
    from dataset import build

warnings.filterwarnings("ignore")
Progress = Callable[[int, str], None]
C_VALUE = 3.0          # chosen by the grid search recorded in reports/metrics.json


def train_model(progress: Progress = lambda pct, msg: None) -> dict:
    reports = CLASSIFIER_PATH.parent.parent / "reports"
    reports.mkdir(exist_ok=True)

    progress(5, "Loading the resume dataset…")
    df = build()
    if len(df) < 200:
        raise RuntimeError("The dataset has too few resumes to train on.")

    X = np.asarray(df.clean_text.tolist(), dtype=object)
    le = LabelEncoder()
    y = le.fit_transform(np.asarray(df.Category.tolist(), dtype=object))

    progress(15, f"Splitting {len(df):,} resumes into training and test sets…")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    progress(30, "Learning the vocabulary (TF-IDF with 1–2 word phrases)…")
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    A_tr = vec.fit_transform(X_tr)
    A_te = vec.transform(X_te)

    progress(55, "Training the classifier (Linear SVM)…")
    clf = LinearSVC(C=C_VALUE, class_weight="balanced", random_state=RANDOM_STATE)
    clf.fit(A_tr, y_tr)

    progress(75, "Testing on resumes the model has never seen…")
    scores = clf.decision_function(A_te)
    pred = scores.argmax(1)
    acc = float(accuracy_score(y_te, pred))
    macro = float(f1_score(y_te, pred, average="macro"))
    weighted = float(f1_score(y_te, pred, average="weighted"))
    top_k = {str(k): float(np.mean([t in row for t, row in zip(y_te, np.argsort(scores, 1)[:, -k:])]))
             for k in range(1, 9)}
    rep = pd.DataFrame(classification_report(y_te, pred, target_names=le.classes_,
                                             output_dict=True, zero_division=0)).T
    per_class = {c: round(float(rep.loc[c, "f1-score"]), 4) for c in le.classes_}

    progress(88, "Saving the model…")
    joblib.dump(vec, VECTORIZER_PATH)
    joblib.dump(clf, CLASSIFIER_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    centroids = {le.classes_[c]: np.asarray(A_tr[y_tr == c].mean(axis=0)).ravel()
                 for c in np.unique(y_tr)}
    joblib.dump(centroids, CATEGORY_CENTROIDS_PATH)
    np.savez(CLASSIFIER_PATH.parent / "split.npz", X_te=X_te, y_te=y_te, X_tr=X_tr, y_tr=y_tr)

    result = {"accuracy": acc, "macro_f1": macro, "weighted_f1": weighted,
              "top_k": top_k, "per_class_f1": per_class}
    (reports / "test_results.json").write_text(json.dumps(result, indent=2))
    rep.round(4).to_csv(reports / "per_class_report.csv")
    METRICS_JSON.write_text(json.dumps({
        "best_params": {"model": "LinearSVC", "clf__C": str(C_VALUE),
                        **{f"tfidf__{k}": str(v) for k, v in TFIDF_PARAMS.items()}},
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "n_classes": int(len(le.classes_)),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2))

    progress(100, f"Done. Test accuracy {acc:.1%}, macro-F1 {macro:.1%}.")
    return result


if __name__ == "__main__":
    t0 = time.time()
    r = train_model(lambda p, m: print(f"[{p:3d}%] {m}"))
    print(f"Finished in {time.time() - t0:.0f}s ->", {k: round(v, 3) for k, v in r.items() if isinstance(v, float)})
