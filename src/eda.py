"""
eda.py
------
Exploratory data analysis. Saves figures to reports/figures/.

Questions we ask of the data before modelling:
  1. Is the label distribution balanced? (decides metric: accuracy vs macro-F1)
  2. How long are resumes, and does length differ by category? (leakage risk)
  3. Which terms are most discriminative per category? (sanity-check TF-IDF)
  4. How much do categories overlap in vocabulary? (expected confusion)
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from .config import FIGURE_DIR, TFIDF_PARAMS
    from .dataset import build
except ImportError:
    from config import FIGURE_DIR, TFIDF_PARAMS
    from dataset import build

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight",
                     "axes.titleweight": "bold", "font.size": 9})


def _save(fig, name: str):
    path = FIGURE_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {name}")


def plot_class_balance(df):
    counts = df.Category.value_counts()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=counts.values, y=counts.index, ax=ax, hue=counts.index,
                legend=False, palette="viridis")
    ax.set_title(f"Resumes per Category (n={len(df)}, {df.Category.nunique()} classes)")
    ax.set_xlabel("Count")
    ax.axvline(counts.mean(), color="crimson", ls="--", lw=1,
               label=f"mean={counts.mean():.0f}")
    ax.legend()
    _save(fig, "01_class_balance.png")
    return counts


def plot_length_distributions(df):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    sns.histplot(df.n_words, bins=50, ax=axes[0], color="steelblue")
    axes[0].set_title("Resume length (words)")
    axes[0].axvline(df.n_words.median(), color="crimson", ls="--")

    sns.histplot(df.years_experience, bins=40, ax=axes[1], color="seagreen")
    axes[1].set_title("Estimated years of experience")

    sns.histplot(df.n_skills, bins=30, ax=axes[2], color="darkorange")
    axes[2].set_title("Distinct skills detected")
    _save(fig, "02_distributions.png")


def plot_length_by_category(df):
    order = df.groupby("Category").n_words.median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.boxplot(data=df, y="Category", x="n_words", order=order, ax=ax,
                hue="Category", legend=False, palette="crest", fliersize=1)
    ax.set_xlim(0, 2500)
    ax.set_title("Resume length by category\n(flat medians => length is not a shortcut feature)")
    _save(fig, "03_length_by_category.png")


def plot_experience_by_category(df):
    order = df.groupby("Category").years_experience.median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.boxplot(data=df, y="Category", x="years_experience", order=order, ax=ax,
                hue="Category", legend=False, palette="flare", fliersize=1)
    ax.set_title("Estimated experience by category")
    _save(fig, "04_experience_by_category.png")


def plot_top_terms(df, n_terms=12, n_cats=8):
    """Top TF-IDF terms per category -- a qualitative check that features make sense."""
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X = vec.fit_transform(df.clean_text)
    terms = np.array(vec.get_feature_names_out())

    cats = df.Category.value_counts().head(n_cats).index
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for ax, cat in zip(axes.ravel(), cats):
        mask = (df.Category == cat).to_numpy()
        mean_tfidf = np.asarray(X[mask].mean(axis=0)).ravel()
        idx = mean_tfidf.argsort()[::-1][:n_terms]
        sns.barplot(x=mean_tfidf[idx], y=terms[idx], ax=ax, color="teal")
        ax.set_title(cat, fontsize=10)
        ax.set_xlabel("")
    fig.suptitle("Highest mean TF-IDF terms per category", fontweight="bold")
    fig.tight_layout()
    _save(fig, "05_top_terms.png")
    return vec, X


def plot_category_similarity(df, vec, X):
    """Cosine similarity between category centroids -> predicts confusions."""
    cats = sorted(df.Category.unique())
    cents = np.vstack([
        np.asarray(X[(df.Category == c).to_numpy()].mean(axis=0)).ravel() for c in cats
    ])
    sim = cosine_similarity(cents)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(sim, xticklabels=cats, yticklabels=cats, cmap="rocket_r",
                ax=ax, square=True, cbar_kws={"label": "cosine similarity"})
    ax.set_title("Category centroid similarity\n(bright off-diagonal cells = classes that will confuse)")
    _save(fig, "06_category_similarity.png")

    # Report the most-overlapping pairs
    np.fill_diagonal(sim, 0)
    pairs = [(cats[i], cats[j], sim[i, j])
             for i in range(len(cats)) for j in range(i + 1, len(cats))]
    return sorted(pairs, key=lambda p: -p[2])[:10]


def plot_skill_heatmap(df):
    bucket_cols = [c for c in df.columns if c.startswith("skills_")]
    agg = df.groupby("Category")[bucket_cols].mean()
    agg.columns = [c.replace("skills_", "") for c in agg.columns]
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(agg, cmap="YlGnBu", ax=ax, annot=False,
                cbar_kws={"label": "mean skills detected"})
    ax.set_title("Skill-bucket profile by category\n(validates the gazetteer against the labels)")
    _save(fig, "07_skill_buckets.png")
    return agg


def main():
    df = build()
    print(f"\nEDA on {df.shape[0]} resumes, {df.Category.nunique()} categories")
    print(f"Figures -> {FIGURE_DIR}\n")

    counts = plot_class_balance(df)
    plot_length_distributions(df)
    plot_length_by_category(df)
    plot_experience_by_category(df)
    vec, X = plot_top_terms(df)
    overlaps = plot_category_similarity(df, vec, X)
    agg = plot_skill_heatmap(df)

    print("\n--- Findings ---")
    ratio = counts.max() / counts.min()
    print(f"Class imbalance ratio (max/min): {ratio:.1f}x  "
          f"[{counts.idxmax()}={counts.max()} vs {counts.idxmin()}={counts.min()}]")
    print(f"TF-IDF matrix: {X.shape[0]} docs x {X.shape[1]} features, "
          f"density={X.nnz / (X.shape[0] * X.shape[1]):.4f}")
    print("\nMost similar category pairs (expected confusions):")
    for a, b, s in overlaps[:6]:
        print(f"  {s:.3f}  {a} <-> {b}")
    print("\nTop skill bucket per category:")
    for cat, row in agg.iterrows():
        print(f"  {cat:24s} {row.idxmax()} ({row.max():.1f})")


if __name__ == "__main__":
    main()
