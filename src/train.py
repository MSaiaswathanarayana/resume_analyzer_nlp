"""
train.py
--------
Trains and compares resume-category classifiers, then persists the winner.

Protocol
--------
* Stratified 80/20 train/test split. The test set is touched exactly once,
  at the very end.
* Model selection uses 5-fold stratified CV **inside the training set only**.
* Primary metric is macro-F1, not accuracy: classes range from 22 (BPO) to
  120 (IT) resumes, a 5.5x imbalance. Accuracy would let a model ignore the
  small classes and still look good; macro-F1 weights every class equally.
* Baseline to beat: DummyClassifier(most_frequent) -- if a real model can't
  clear a stratified-random baseline, the features are worthless.

Usage:  python train.py [--tune] [--no-save]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from .config import (CV_FOLDS, RANDOM_STATE, TEST_SIZE, TFIDF_PARAMS,
                         CLASSIFIER_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH,
                         CATEGORY_CENTROIDS_PATH, METRICS_JSON)
    from .dataset import build
except ImportError:
    from config import (CV_FOLDS, RANDOM_STATE, TEST_SIZE, TFIDF_PARAMS,
                        CLASSIFIER_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH,
                        CATEGORY_CENTROIDS_PATH, METRICS_JSON)
    from dataset import build


def candidate_models() -> dict:
    """The models we compare. All are linear//sparse-friendly except RF."""
    return {
        "Dummy (baseline)": DummyClassifier(strategy="stratified",
                                            random_state=RANDOM_STATE),
        "MultinomialNB": MultinomialNB(alpha=0.1),
        # ComplementNB is the imbalance-aware variant of MultinomialNB.
        "ComplementNB": ComplementNB(alpha=0.3),
        "LogisticRegression": LogisticRegression(
            max_iter=2000, C=10, class_weight="balanced",
            random_state=RANDOM_STATE),
        "LinearSVC": LinearSVC(C=1.0, class_weight="balanced",
                               random_state=RANDOM_STATE),
        "SGD (hinge)": SGDClassifier(
            loss="hinge", alpha=1e-5, max_iter=3000, class_weight="balanced",
            random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1,
            class_weight="balanced_subsample", random_state=RANDOM_STATE),
    }


def compare_models(X_train_text, y_train) -> pd.DataFrame:
    """5-fold CV inside the training set. No test data is seen here."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                         random_state=RANDOM_STATE)
    rows = []
    for name, clf in candidate_models().items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("clf", clf),
        ])
        t0 = time.time()
        f1 = cross_val_score(pipe, X_train_text, y_train, cv=cv,
                             scoring="f1_macro", n_jobs=1)
        acc = cross_val_score(pipe, X_train_text, y_train, cv=cv,
                              scoring="accuracy", n_jobs=1)
        rows.append({
            "model": name,
            "cv_f1_macro": f1.mean(),
            "cv_f1_std": f1.std(),
            "cv_accuracy": acc.mean(),
            "fit_seconds": time.time() - t0,
        })
        print(f"  {name:22s} F1={f1.mean():.4f} (+/-{f1.std():.3f})  "
              f"acc={acc.mean():.4f}  [{time.time() - t0:.1f}s]")
    return pd.DataFrame(rows).sort_values("cv_f1_macro", ascending=False)


def tune_best(X_train_text, y_train):
    """
    Grid-search the winning family (linear models on TF-IDF).

    We tune the vectorizer and the regularisation strength together because
    they interact: a larger vocabulary needs stronger regularisation.
    """
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(sublinear_tf=True)),
        ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    # Minimal grid: 2 ngram options x 3 C values = 6 fits x 5 folds = 30 fits.
    # min_df/max_df/max_features are fixed at the values EDA already showed
    # were reasonable, so this grid answers exactly one open question --
    # does a bigram vocabulary and/or a different regularisation strength
    # beat the config.py defaults -- rather than re-deriving them from
    # scratch on a single CPU core.
    grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [3],
        "tfidf__max_df": [0.85],
        "tfidf__max_features": [30_000],
        "clf__C": [0.3, 1.0, 3.0],
    }
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                         random_state=RANDOM_STATE)
    gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1, verbose=1)
    gs.fit(X_train_text, y_train)
    print(f"\n  best CV macro-F1: {gs.best_score_:.4f}")
    print(f"  best params: {gs.best_params_}")
    return gs.best_estimator_, gs.best_params_, gs.best_score_


def main(tune: bool = False, save: bool = True, skip_compare: bool = False):
    df = build()
    # pandas 3.x backs string columns with PyArrow; `.values` yields an
    # ArrowExtensionArray that sklearn's fancy indexing cannot slice.
    # Force a plain numpy object array.
    X_text = np.asarray(df.clean_text.tolist(), dtype=object)
    le = LabelEncoder()
    y = le.fit_transform(np.asarray(df.Category.tolist(), dtype=object))

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_text, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_tr)}  Test: {len(X_te)}  Classes: {len(le.classes_)}\n")

    if skip_compare:
        results = pd.read_csv(CLASSIFIER_PATH.parent.parent / "reports" /
                              "model_comparison.csv")
        print("=== Using cached model comparison ===")
        print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    else:
        print("=== Model comparison (5-fold CV on training set) ===")
        results = compare_models(X_tr, y_tr)
        print("\n" + results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if tune:
        print("\n=== Hyper-parameter tuning ===")
        best_model, best_params, best_cv = tune_best(X_tr, y_tr)
    else:
        # With cached results (--skip-compare) always use the model the app is
        # built around; otherwise the first row of an old table could be RandomForest.
        winner = "LinearSVC" if skip_compare else results.iloc[0]["model"]
        print(f"\nWinner by CV macro-F1: {winner}")
        best_model = Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("clf", candidate_models()[winner]),
        ])
        best_params = {"model": winner, **TFIDF_PARAMS}
        best_cv = float(results.iloc[0]["cv_f1_macro"])
        best_model.fit(X_tr, y_tr)

    if save:
        # Persist vectorizer and classifier separately so downstream modules
        # (matcher, scorer) can reuse the *same* fitted vocabulary.
        vec = best_model.named_steps["tfidf"]
        clf = best_model.named_steps["clf"]
        joblib.dump(vec, VECTORIZER_PATH)
        joblib.dump(clf, CLASSIFIER_PATH)
        joblib.dump(le, LABEL_ENCODER_PATH)

        # Category centroids in TF-IDF space -- used by the matcher for
        # "how close is this resume to a typical X resume?"
        Xtr_vec = vec.transform(X_tr)
        centroids = {
            le.classes_[c]: np.asarray(Xtr_vec[y_tr == c].mean(axis=0)).ravel()
            for c in np.unique(y_tr)
        }
        joblib.dump(centroids, CATEGORY_CENTROIDS_PATH)
        print(f"\n[save] model artifacts -> {CLASSIFIER_PATH.parent}")

        results.to_csv(CLASSIFIER_PATH.parent.parent / "reports" /
                       "model_comparison.csv", index=False)
        METRICS_JSON.write_text(json.dumps({
            "best_params": {k: str(v) for k, v in best_params.items()},
            "best_cv_f1_macro": best_cv,
            "n_train": len(X_tr), "n_test": len(X_te),
            "n_classes": len(le.classes_),
        }, indent=2))

    # Hand the held-out split to evaluate.py via a small side file so the
    # evaluation script reproduces the exact same partition.
    np.savez(CLASSIFIER_PATH.parent / "split.npz",
             X_te=X_te, y_te=y_te, X_tr=X_tr, y_tr=y_tr)
    return best_model, le, (X_te, y_te)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true",
                    help="run GridSearchCV (slow, ~10 min)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--skip-compare", action="store_true",
                    help="reuse cached model_comparison.csv instead of re-running CV")
    a = ap.parse_args()
    main(tune=a.tune, save=not a.no_save, skip_compare=a.skip_compare)
