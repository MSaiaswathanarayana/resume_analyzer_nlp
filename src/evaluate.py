"""
evaluate.py
-----------
Final evaluation on the held-out test set. Run AFTER train.py.

This script is deliberately separate from train.py so the test set is
touched exactly once, by code that does no model selection.

Beyond the usual accuracy/F1 report, it answers one specific question:
    "Is the ~69% top-1 ceiling a modelling failure, or is it label ambiguity?"
The evidence is top-k accuracy. If the true label is almost always inside
the model's top 3 guesses, the model has learned the vocabulary fine and
the bottleneck is that a single ground-truth label cannot describe a resume
that is honestly both ACCOUNTANT and FINANCE.
"""

from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

try:
    from .config import (CLASSIFIER_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH,
                         FIGURE_DIR, MODEL_DIR, REPORT_DIR)
except ImportError:
    from config import (CLASSIFIER_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH,
                        FIGURE_DIR, MODEL_DIR, REPORT_DIR)

sns.set_theme(style="white")
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 9})


def decision_scores(clf, X):
    """
    Uniform score matrix regardless of estimator type.

    LinearSVC/SGD expose `decision_function`; NB/LogReg/RF expose
    `predict_proba`. Top-k only needs a consistent ranking, so either works
    as long as we don't mix them up.
    """
    if hasattr(clf, "decision_function"):
        s = clf.decision_function(X)
        # Binary case returns 1-D; not applicable here (24 classes) but guard.
        return s if s.ndim == 2 else np.c_[-s, s]
    return clf.predict_proba(X)


def top_k_accuracy(scores, y_true, k: int) -> float:
    """Fraction of samples whose true label is in the k highest-scored classes."""
    topk = np.argsort(scores, axis=1)[:, -k:]
    return float(np.mean([y in row for y, row in zip(y_true, topk)]))


def plot_confusion(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, xticklabels=classes, yticklabels=classes, cmap="Blues",
                vmin=0, vmax=1, square=True, ax=ax,
                cbar_kws={"label": "row-normalised rate"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised)\nbright off-diagonal = systematic confusion")
    fig.savefig(FIGURE_DIR / "08_confusion_matrix.png")
    plt.close(fig)
    return cm


def plot_per_class_f1(report_df):
    d = report_df.sort_values("f1-score")
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["crimson" if v < 0.5 else "steelblue" for v in d["f1-score"]]
    ax.barh(d.index, d["f1-score"], color=colors)
    ax.axvline(d["f1-score"].mean(), ls="--", color="black", lw=1,
               label=f"macro avg = {d['f1-score'].mean():.3f}")
    ax.set_xlabel("F1-score")
    ax.set_title("Per-class F1 on held-out test set\n(red = below 0.5)")
    ax.legend()
    fig.savefig(FIGURE_DIR / "09_per_class_f1.png")
    plt.close(fig)


def plot_topk_curve(scores, y_true, kmax=8):
    ks = list(range(1, kmax + 1))
    accs = [top_k_accuracy(scores, y_true, k) for k in ks]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, accs, marker="o", color="darkgreen")
    for k, a in zip(ks, accs):
        ax.annotate(f"{a:.3f}", (k, a), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xlabel("k")
    ax.set_ylabel("Top-k accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, ls=":", color="grey")
    ax.set_title("Top-k accuracy\nsteep k=1->3 rise means the label is ambiguous, not missing")
    ax.grid(alpha=.3)
    fig.savefig(FIGURE_DIR / "10_topk_accuracy.png")
    plt.close(fig)
    return dict(zip(ks, accs))


def confused_pairs(cm, classes, top=10):
    """Largest off-diagonal confusion rates, symmetrised."""
    pairs = []
    n = len(classes)
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append((classes[i], classes[j], cm[i, j]))
    return sorted(pairs, key=lambda p: -p[2])[:top]


def main():
    clf = joblib.load(CLASSIFIER_PATH)
    vec = joblib.load(VECTORIZER_PATH)
    le = joblib.load(LABEL_ENCODER_PATH)
    split = np.load(MODEL_DIR / "split.npz", allow_pickle=True)
    X_te, y_te = split["X_te"], split["y_te"]

    X = vec.transform(X_te)
    y_pred = clf.predict(X)
    scores = decision_scores(clf, X)
    classes = list(le.classes_)

    acc = accuracy_score(y_te, y_pred)
    f1m = f1_score(y_te, y_pred, average="macro")
    f1w = f1_score(y_te, y_pred, average="weighted")

    print("=" * 62)
    print("HELD-OUT TEST SET RESULTS")
    print("=" * 62)
    print(f"n = {len(y_te)}   classes = {len(classes)}")
    print(f"Accuracy      : {acc:.4f}")
    print(f"Macro F1      : {f1m:.4f}")
    print(f"Weighted F1   : {f1w:.4f}")

    topk = plot_topk_curve(scores, y_te)
    print("\nTop-k accuracy:")
    for k in (1, 2, 3, 5):
        print(f"  top-{k}: {topk[k]:.4f}")

    rep = classification_report(y_te, y_pred, target_names=classes,
                                output_dict=True, zero_division=0)
    rep_df = pd.DataFrame(rep).T.loc[classes]
    print("\n" + classification_report(y_te, y_pred, target_names=classes,
                                       zero_division=0))

    cm = plot_confusion(y_te, y_pred, classes)
    plot_per_class_f1(rep_df)

    print("Most confused pairs (true -> predicted):")
    for a, b, r in confused_pairs(cm, classes):
        print(f"  {r:.2f}  {a} -> {b}")

    out = {
        "accuracy": acc, "macro_f1": f1m, "weighted_f1": f1w,
        "top_k": {str(k): v for k, v in topk.items()},
        "per_class_f1": rep_df["f1-score"].round(4).to_dict(),
        "worst_classes": rep_df["f1-score"].nsmallest(5).round(4).to_dict(),
        "best_classes": rep_df["f1-score"].nlargest(5).round(4).to_dict(),
    }
    (REPORT_DIR / "test_results.json").write_text(json.dumps(out, indent=2))
    rep_df.round(4).to_csv(REPORT_DIR / "per_class_report.csv")
    print(f"\n[save] {REPORT_DIR/'test_results.json'}")
    return out


if __name__ == "__main__":
    main()
