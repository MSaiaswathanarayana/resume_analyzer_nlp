"""
dataset.py
----------
Builds the modelling table from the raw CSV.

Cleaning 2.5k long resumes with POS-tagged lemmatisation is expensive
(~2-4 min single-core), so the result is cached to parquet. Re-running is
then instant unless `--force` is passed.

Output columns:
    ID, Category, raw_text, clean_text, + engineered numeric features
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool, cpu_count

import pandas as pd

try:
    from .config import (RAW_CSV, CLEAN_PARQUET, MIN_TOKENS,
                         CORPUS_SNAPSHOT_DATE)
    from .preprocessing import clean_text, normalise
    from .parser import parse_resume
    from .skills_db import CANON_TO_BUCKET, ALL_BUCKETS
except ImportError:
    from config import (RAW_CSV, CLEAN_PARQUET, MIN_TOKENS,
                        CORPUS_SNAPSHOT_DATE)
    from preprocessing import clean_text, normalise
    from parser import parse_resume
    from skills_db import CANON_TO_BUCKET, ALL_BUCKETS


def _process_one(text: str) -> dict:
    """Clean + parse a single resume. Top-level so it is picklable by Pool."""
    rec = parse_resume(text, reference_date=CORPUS_SNAPSHOT_DATE)
    exp, edu = rec["experience"], rec["education"]

    bucket_counts = {f"skills_{b}": 0 for b in ALL_BUCKETS}
    for s in rec["skills"]:
        b = CANON_TO_BUCKET.get(s)
        if b:
            bucket_counts[f"skills_{b}"] += 1

    return {
        "clean_text": clean_text(text),
        "norm_text": normalise(text),
        "n_words": rec["n_words"],
        "n_chars": rec["n_chars"],
        "n_sections": len(rec["sections_found"]),
        "n_skills": rec["n_skills"],
        "years_experience": exp["years_experience"],
        "n_positions": exp["n_positions"],
        "seniority": exp["seniority"],
        "highest_degree": edu["highest_degree"] or "None",
        "degree_rank": edu["highest_degree_rank"],
        "has_email": bool(rec["contact"]["emails"]),
        "has_phone": bool(rec["contact"]["phones"]),
        "has_summary": "summary" in rec["sections_found"],
        "has_education_sec": "education" in rec["sections_found"],
        "has_skills_sec": "skills" in rec["sections_found"],
        "top_skills": ", ".join(list(rec["skills"])[:10]),
        **bucket_counts,
    }


def build(force: bool = False, workers: int | None = None) -> pd.DataFrame:
    if CLEAN_PARQUET.exists() and not force:
        print(f"[cache] loading {CLEAN_PARQUET.name}")
        return pd.read_parquet(CLEAN_PARQUET)

    print(f"[load] {RAW_CSV}")
    df = pd.read_csv(RAW_CSV)
    df = df[["ID", "Resume_str", "Category"]].rename(columns={"Resume_str": "raw_text"})

    # Deduplicate: 2 resumes are byte-identical duplicates. Leaving them in
    # risks the same document landing in both train and test, which quietly
    # inflates the score.
    before = len(df)
    df = df.drop_duplicates(subset=["raw_text"]).reset_index(drop=True)
    print(f"[dedup] removed {before - len(df)} duplicate resume(s)")

    workers = workers or max(1, cpu_count() - 1)
    print(f"[process] {len(df)} resumes on {workers} worker(s)...")
    t0 = time.time()
    with Pool(workers) as pool:
        feats = pool.map(_process_one, df.raw_text.tolist(), chunksize=32)
    print(f"[process] done in {time.time() - t0:.1f}s")

    out = pd.concat([df, pd.DataFrame(feats)], axis=1)

    # Drop resumes too short to model
    short = out.clean_text.str.split().str.len() < MIN_TOKENS
    if short.any():
        print(f"[filter] dropping {short.sum()} resume(s) under {MIN_TOKENS} tokens")
        out = out[~short].reset_index(drop=True)

    out.to_parquet(CLEAN_PARQUET, index=False)
    print(f"[save] {CLEAN_PARQUET}  shape={out.shape}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild, ignore cache")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    df = build(force=args.force, workers=args.workers)
    print("\nShape:", df.shape)
    print("\nCategories:", df.Category.nunique())
    print(df[["n_words", "n_skills", "years_experience", "n_sections"]].describe().round(2))
