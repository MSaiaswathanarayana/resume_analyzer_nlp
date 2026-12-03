"""
preprocessing.py
----------------
Text cleaning pipeline for resume documents.

Design decision: we keep TWO versions of every resume.

  1. `clean_text`  -> aggressive: lowercased, lemmatised, stopwords removed.
                      Used for TF-IDF / ML models.
  2. `normalised`  -> light: whitespace fixed, casing preserved.
                      Used for regex extraction (emails, phones, sections),
                      because lowercasing destroys "B.Tech" vs "btech" and
                      removing punctuation destroys "john@mail.com".

Mixing these two up is the most common bug in resume-NLP projects.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

try:
    from bs4 import BeautifulSoup
except ImportError:          # bs4 is optional; regex fallback is used instead
    BeautifulSoup = None

try:
    import nltk
    from nltk.corpus import stopwords, wordnet
    from nltk.stem import WordNetLemmatizer
    _HAS_NLTK = True
except ImportError:
    nltk = None
    _HAS_NLTK = False

try:
    from .config import DOMAIN_STOPWORDS
except ImportError:  # running as a script
    from config import DOMAIN_STOPWORDS


# ----------------------------------------------------------------------
# One-time NLTK bootstrap
# ----------------------------------------------------------------------
def ensure_nltk() -> bool:
    """Download the corpora we need, quietly, only if missing.
    Returns True when everything needed is available, False otherwise
    (no internet / NLTK not installed) so the app can degrade instead of crash."""
    if not _HAS_NLTK:
        return False
    ok = True
    for pkg, path in [
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
        ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                if not nltk.download(pkg, quiet=True):
                    ok = False
            except Exception:
                ok = False
    return ok


NLTK_READY = ensure_nltk()
_LEMMATIZER = WordNetLemmatizer() if NLTK_READY else None

_FALLBACK_STOPWORDS = frozenset("""a about above after again all am an and any are as at be because been
before being below between both but by can did do does doing down during each few for from further had has
have having he her here hers him his how i if in into is it its just me more most my no nor not now of off
on once only or other our out over own same she should so some such than that the their them then there
these they this those through to too under until up very was we were what when where which while who whom
why will with you your""".split())


@lru_cache(maxsize=1)
def _stopword_set() -> frozenset[str]:
    base = set(stopwords.words("english")) if NLTK_READY else set(_FALLBACK_STOPWORDS)
    return frozenset(base | DOMAIN_STOPWORDS)


# ----------------------------------------------------------------------
# Regex patterns (compiled once)
# ----------------------------------------------------------------------
RE_HTML_TAG = re.compile(r"<[^>]+>")
RE_URL = re.compile(
    r"https?://\S+"
    r"|www\.\S+"
    # bare profile domains: "github.com/foo", "linkedin.com/in/foo"
    r"|(?:github|linkedin|gitlab|kaggle|medium|behance|dribbble)\.com/\S+",
    re.IGNORECASE,
)
RE_EMAIL = re.compile(r"[\w\.\-\+]+@[\w\-]+\.[\w\.\-]+")
RE_PHONE = re.compile(
    r"(?:\+?\d{1,3}[\s\-\.]?)?(?:\(?\d{3}\)?[\s\-\.]?)\d{3}[\s\-\.]?\d{4}\b"
)
RE_PHONE_INTL = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s\-\.]?)?(?:\d{5}[\s\-\.]?\d{5}|\d{10})(?!\d)"
)
RE_NON_ALPHA = re.compile(r"[^a-z\s\+\#]")     # keep + and # for "c++", "c#"
RE_MULTISPACE = re.compile(r"\s+")
# Bullets are removed only where they are bullets: a dash at the START of a line
# ("- Led a team") or a real bullet glyph. A dash between words or dates
# ("Jan 2015 - Mar 2018") must survive or date ranges become unparseable.
RE_BULLET = re.compile(r"(?m)^[ \t]*[\u2022\u25cf\u25aa\u00b7\*\-–—]+[ \t]+|[\u2022\u25cf\u25aa\u00b7][ \t]*")


# ----------------------------------------------------------------------
# Light normalisation (regex-extraction friendly)
# ----------------------------------------------------------------------
def strip_html(text: str) -> str:
    """Remove HTML markup. Falls back to regex if the parser chokes."""
    if "<" not in text:
        return text
    if BeautifulSoup is None:
        return RE_HTML_TAG.sub(" ", text)
    try:
        return BeautifulSoup(text, "html.parser").get_text(separator=" ")
    except Exception:
        return RE_HTML_TAG.sub(" ", text)


def normalise(text: str) -> str:
    """
    Light-touch clean: unicode-normalise, drop bullets, collapse whitespace.
    Casing and punctuation are PRESERVED for downstream regex extraction.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = text.replace("\xa0", " ")
    text = strip_html(text)
    text = RE_BULLET.sub(" ", text)
    text = RE_MULTISPACE.sub(" ", text)
    return text.strip()


# ----------------------------------------------------------------------
# Aggressive cleaning (model-friendly)
# ----------------------------------------------------------------------
def _wordnet_pos(treebank_tag: str) -> str:
    """Map Penn Treebank POS tags to the WordNet tags the lemmatiser wants."""
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def clean_text(text: str, lemmatise: bool = True, min_len: int = 2) -> str:
    """
    Full cleaning pipeline for ML features.

    Steps: normalise -> strip URL/email/phone -> lowercase -> drop non-alpha
           -> tokenise -> drop stopwords & short tokens -> POS-aware lemmatise
    """
    text = normalise(text)
    text = RE_URL.sub(" ", text)
    text = RE_EMAIL.sub(" ", text)
    text = RE_PHONE.sub(" ", text)
    text = text.lower()
    text = RE_NON_ALPHA.sub(" ", text)
    text = RE_MULTISPACE.sub(" ", text).strip()

    tokens = [t for t in text.split() if len(t) > min_len and t not in _stopword_set()]

    if lemmatise and tokens and NLTK_READY:
        tagged = nltk.pos_tag(tokens)
        tokens = [
            _LEMMATIZER.lemmatize(tok, _wordnet_pos(pos)) for tok, pos in tagged
        ]
        # lemmatising can re-introduce stopwords ("skills" -> "skill")
        tokens = [t for t in tokens if t not in _stopword_set()]

    return " ".join(tokens)


# ----------------------------------------------------------------------
# Contact-info extraction (uses the *normalised* text, not clean_text)
# ----------------------------------------------------------------------
def extract_contact(text: str) -> dict:
    """Pull email / phone / links out of a resume."""
    text = normalise(text)
    emails = RE_EMAIL.findall(text)
    # RE_PHONE is kept untouched (the model was trained with it); contact
    # detection additionally accepts Indian / international layouts such as
    # "+91 98765 43210" or "98765-43210".
    phones = RE_PHONE.findall(text) + RE_PHONE_INTL.findall(text)
    urls = [u.rstrip(".,;:)>]\"'") for u in RE_URL.findall(text)]

    linkedin = [u for u in urls if "linkedin" in u.lower()]
    github = [u for u in urls if "github" in u.lower()]

    return {
        "emails": sorted(set(emails)),
        "phones": sorted({p.strip() for p in phones}),
        "linkedin": linkedin[:1],
        "github": github[:1],
        "urls": sorted(set(urls))[:5],
    }


if __name__ == "__main__":
    sample = """
    <div>JOHN DOE &bull; Senior Data Scientist</div>
    Contact: john.doe@example.com | (555) 123-4567 | github.com/johndoe
    Managed machine-learning pipelines and built scalable models in Python.
    """
    print("NORMALISED :", normalise(sample)[:120])
    print("CLEANED    :", clean_text(sample))
    print("CONTACT    :", extract_contact(sample))
