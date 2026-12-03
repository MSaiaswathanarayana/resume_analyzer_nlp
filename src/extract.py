"""
extract.py
----------
Turns an uploaded file into plain text.

Supported: .txt .md .pdf .docx .csv and images (.png .jpg .jpeg .webp .bmp .tiff).
Images and scanned PDFs go through Tesseract OCR when it is installed.
Every failure is turned into a readable ExtractionError message so the web
app can show it to the user instead of crashing.
"""

from __future__ import annotations

import io
from pathlib import Path

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TEXT_EXT = {".txt", ".md"}
ALLOWED_EXT = TEXT_EXT | IMAGE_EXT | {".pdf", ".docx", ".csv"}


class ExtractionError(Exception):
    """Raised with a user-friendly message."""


# --------------------------------------------------------------------------- OCR
# Two engines are supported and chosen automatically:
#   1. Tesseract   - a separate program (https://github.com/UB-Mannheim/tesseract/wiki).
#                    We look in PATH and in the usual install folders, so it works
#                    even when the installer did not add it to PATH.
#   2. RapidOCR    - installs with plain pip (`pip install rapidocr-onnxruntime`),
#                    no separate program needed.
# If neither is available the user gets a short, actionable message.

import os
import shutil
import sys
import threading

_ocr_lock = threading.Lock()
_rapid = None
_rapid_failed = False

OCR_HELP = (
    "Photo reading needs a one-time setup. Easiest fix: stop the app, run  "
    "pip install rapidocr-onnxruntime  and start it again (no other program needed). "
    "Or install Tesseract OCR (see README). Until then, paste the text or upload a PDF / DOCX."
)


def find_tesseract() -> str | None:
    """Locate the Tesseract program: env var, PATH, then the usual install folders."""
    cands = [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract")]
    if sys.platform.startswith("win"):
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"),
                     os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):
            if base:
                cands.append(os.path.join(base, "Tesseract-OCR", "tesseract.exe"))
        cands += [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                  r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"]
    else:
        cands += ["/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract"]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def _tesseract_ready() -> bool:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return find_tesseract() is not None


def _get_rapid():
    global _rapid, _rapid_failed
    if _rapid is not None or _rapid_failed:
        return _rapid
    with _ocr_lock:
        if _rapid is None and not _rapid_failed:
            try:
                from rapidocr_onnxruntime import RapidOCR
                _rapid = RapidOCR()
            except Exception:
                _rapid_failed = True
    return _rapid


def ocr_status() -> dict:
    """What can read photos on this computer right now (shown in the website)."""
    tess = _tesseract_ready()
    rapid = _get_rapid() is not None
    engine = "tesseract" if tess else "rapidocr" if rapid else None
    return {"available": engine is not None, "engine": engine, "tesseract": tess,
            "tesseract_path": find_tesseract(), "rapidocr": rapid, "help": None if engine else OCR_HELP}


def _prepare(img):
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):                       # flatten transparency onto white
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")
    longest = max(img.size)
    if longest > 3200:                                         # huge photos: shrink, OCR time is quadratic
        k = 3200 / longest
        img = img.resize((int(img.width * k), int(img.height * k)))
    elif img.width < 1400:                                     # small screenshots OCR badly: upscale
        k = 1400 / img.width
        img = img.resize((1400, int(img.height * k)))
    return img


def _ocr_tesseract(img) -> str:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = find_tesseract()
    gray = img.convert("L")
    text = pytesseract.image_to_string(gray, config="--oem 3 --psm 4")
    if len(text.split()) < 15:                                 # layout guess failed: try auto page segmentation
        text = pytesseract.image_to_string(gray, config="--oem 3 --psm 3") or text
    return text


def _ocr_rapid(img) -> str:
    import numpy as np
    engine = _get_rapid()
    result, _ = engine(np.array(img))
    if not result:
        return ""
    rows = []                                                  # (y_center, x_left, text)
    for box, text, *_ in result:
        ys = [p[1] for p in box]; xs = [p[0] for p in box]
        rows.append(((min(ys) + max(ys)) / 2, min(xs), max(ys) - min(ys), text))
    rows.sort(key=lambda r: (r[0], r[1]))
    lines, cur, cur_y, cur_h = [], [], None, 1
    for yc, x, h, t in rows:                                   # merge boxes that sit on the same text line
        if cur and abs(yc - cur_y) <= max(8, 0.6 * cur_h):
            cur.append((x, t))
        else:
            if cur:
                lines.append(" ".join(t2 for _, t2 in sorted(cur)))
            cur, cur_y, cur_h = [(x, t)], yc, h
    if cur:
        lines.append(" ".join(t2 for _, t2 in sorted(cur)))
    return "\n".join(lines)


def _ocr_image(img) -> str:
    img = _prepare(img)
    errors = []
    if _tesseract_ready():
        try:
            return _ocr_tesseract(img)
        except Exception as exc:                               # fall through to the other engine
            errors.append(exc)
    if _get_rapid() is not None:
        try:
            return _ocr_rapid(img)
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise ExtractionError("The image could not be read (" + type(errors[-1]).__name__ +
                              "). Try a sharper picture, or paste the text instead.")
    raise ExtractionError(OCR_HELP)


def _pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ExtractionError("PDF support missing. Run: pip install pypdf")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                raise ExtractionError("This PDF is password protected.")
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
    except ExtractionError:
        raise
    except Exception:
        raise ExtractionError("This PDF could not be opened. It may be damaged.")

    if len(text.split()) >= 15:
        return text

    # Scanned PDF -> render pages and OCR them
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(data)
        pages = []
        for i in range(min(len(pdf), 4)):
            pages.append(_ocr_image(pdf[i].render(scale=2.5).to_pil()))
        return "\n".join(pages)
    except ExtractionError:
        raise
    except Exception:
        return text


def _docx_text(data: bytes) -> str:
    try:
        import docx
    except ImportError:
        raise ExtractionError("DOCX support missing. Run: pip install python-docx")
    try:
        d = docx.Document(io.BytesIO(data))
    except Exception:
        raise ExtractionError("This Word file could not be opened. Is it a real .docx?")
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:                      # many CV templates are tables
        for row in t.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def _csv_texts(data: bytes) -> list[str]:
    import pandas as pd
    try:
        df = pd.read_csv(io.BytesIO(data))
    except Exception:
        raise ExtractionError("Could not read this CSV file.")
    col = next((c for c in df.columns
                if "resume" in str(c).lower() or "text" in str(c).lower()), df.columns[0])
    return [t for t in df[col].astype(str).tolist() if t.strip()]


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise ExtractionError(
            f"'{ext or 'this'}' files are not supported. Use PDF, DOCX, TXT or an image.")
    if not data:
        raise ExtractionError("The file is empty.")

    if ext in TEXT_EXT:
        text = data.decode("utf-8", errors="ignore")
    elif ext == ".pdf":
        text = _pdf_text(data)
    elif ext == ".docx":
        text = _docx_text(data)
    elif ext == ".csv":
        text = "\n\n".join(_csv_texts(data))
    else:
        from PIL import Image
        try:
            text = _ocr_image(Image.open(io.BytesIO(data)))
        except ExtractionError:
            raise
        except Exception:
            raise ExtractionError("This image could not be opened.")

    text = text.replace("\x00", " ").strip()
    if len(text.split()) < 20:
        raise ExtractionError(
            "Very little text was found in this file (under 20 words). If it is a "
            "scan or photo, make sure it is sharp and well lit, or paste the text instead.")
    return text


def extract_many(filename: str, data: bytes) -> list[str]:
    """For bulk screening: a CSV yields many resumes, anything else yields one."""
    if Path(filename).suffix.lower() == ".csv":
        return _csv_texts(data)
    return [extract_text(filename, data)]
