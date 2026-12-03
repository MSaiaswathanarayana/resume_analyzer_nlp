"""
config.py
---------
Single source of truth for paths and hyper-parameters.
Keeping this in one file means no magic strings scattered across the codebase.
"""

from pathlib import Path

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

RAW_CSV = DATA_DIR / "Resume.csv"
CLEAN_PARQUET = DATA_DIR / "resumes_clean.parquet"

for _d in (DATA_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# Artifact filenames
# ----------------------------------------------------------------------
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
CLASSIFIER_PATH = MODEL_DIR / "resume_classifier.joblib"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
CATEGORY_CENTROIDS_PATH = MODEL_DIR / "category_centroids.joblib"
METRICS_JSON = REPORT_DIR / "metrics.json"

# ----------------------------------------------------------------------
# Modelling hyper-parameters
# ----------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TFIDF_PARAMS = dict(
    max_features=30_000,
    ngram_range=(1, 2),
    min_df=3,          # kill typos / OCR noise that appear in <3 resumes
    max_df=0.85,       # kill boilerplate that appears in >85% of resumes
    sublinear_tf=True, # log-scale TF: resumes are long, raw counts explode
)

# Resume-specific junk tokens. These appear in almost every resume on the
# LiveCareer template and carry zero signal for job-category prediction.
DOMAIN_STOPWORDS = {
    "resume", "cv", "curriculum", "vitae", "name", "address", "phone",
    "email", "city", "state", "company", "name", "responsible",
    "duty", "duties", "work", "worked", "working", "job", "role",
    "year", "years", "month", "months", "day", "daily", "week",
    "experience", "experienced", "skill", "skills", "ability",
    "including", "various", "etc", "also", "well", "new", "us",
}

# Minimum tokens a resume must have to be usable
MIN_TOKENS = 20

# ----------------------------------------------------------------------
# Corpus snapshot date  -- IMPORTANT
# ----------------------------------------------------------------------
# Resumes say "Jan 2016 to Current". "Current" means *the day the resume was
# written*, not the day we run the code. Resolving it against datetime.now()
# silently adds (today - scrape_date) years of phantom tenure to every
# candidate who had a job at scrape time, which inflated our median estimate
# from ~10 to ~18 years.
#
# Year-mention frequency across this corpus peaks at 2014 and collapses after
# 2017 (2018: 316 mentions, 2019: 175, 2020: 142), so the export was made
# around 2019. We anchor "Current" there for DATASET rows.
#
# For a *live* resume uploaded by a user today, pass reference_date=None and
# the parser falls back to datetime.now(), which is correct in that context.
from datetime import datetime  # noqa: E402

CORPUS_SNAPSHOT_DATE = datetime(2019, 1, 1)
