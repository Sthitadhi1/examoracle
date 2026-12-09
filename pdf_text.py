"""
Text extraction with OCR for scanned material.

Typed PDFs already contain text, so pypdf reads it directly (fast, exact).
Scanned PDFs and phone photos contain only pictures of text: for those pages
the image is rendered and read with OCR (RapidOCR, which runs on the CPU and
needs no separate install).

    page_texts("papers/dbms_2021.pdf")   -> ["text of page 1", "text of page 2", ...]
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from pypdf import PdfReader

IMAGE_TYPES = (".png", ".jpg", ".jpeg")
SUPPORTED_TYPES = (".pdf",) + IMAGE_TYPES

MIN_TEXT_CHARS = 20  # a page with less real text than this is treated as scanned
RENDER_SCALE = 2     # 2 x 72 dpi = 144 dpi: sharp enough for OCR, still fast
PAGE_BREAK = "\f"    # separates the two halves of a two-page scan


def list_files(folder: Path):
    """Every PDF or image in the folder, in name order."""
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in SUPPORTED_TYPES)


@lru_cache(maxsize=1)
def ocr_engine():
    """Load the OCR models once, and only when a scanned page actually needs them."""
    from rapidocr import RapidOCR
    return RapidOCR(params={"Global.log_level": "critical"})


MARKS_COLUMN = re.compile(r"^[\dε\s]{1,12}$")  # "5", "3 2 2": the Marks / BL / CO / PO columns


def ocr_lines(image: Image.Image) -> str:
    """OCR one page and rebuild its lines top to bottom, left to right."""
    result = ocr_engine()(np.array(image.convert("RGB")))
    if result.boxes is None:
        return ""
    boxes = [(b[:, 1].mean(), b[:, 0].min(), np.ptp(b[:, 1]), t)
             for b, t in zip(result.boxes, result.txts) if not MARKS_COLUMN.match(t)]
    if not boxes:
        return ""
    tolerance = np.median([h for _, _, h, _ in boxes]) * 0.5
    rows = []
    for y, x, _, text in sorted(boxes):
        if rows and abs(y - rows[-1][0]) <= tolerance:
            rows[-1][1].append((x, text))
        else:
            rows.append([y, [(x, text)]])
    return "\n".join("  ".join(t for _, t in sorted(parts)) for _, parts in rows)


def ocr_image(image: Image.Image) -> str:
    """OCR a page. A landscape scan of two pages side by side is read as two pages."""
    w, h = image.size
    if w > 1.2 * h:
        halves = [image.crop((0, 0, w // 2, h)), image.crop((w // 2, 0, w, h))]
        return PAGE_BREAK.join(ocr_lines(half) for half in halves)
    return ocr_lines(image)


def page_texts(path: Path, log=print):
    """Return the text of every page. Pages without real text go through OCR."""
    path = Path(path)
    if path.suffix.lower() in IMAGE_TYPES:
        log(f"OCR: {path.name}")
        return [ocr_image(Image.open(path))]

    texts = [page.extract_text() or "" for page in PdfReader(path).pages]
    scanned = [i for i, t in enumerate(texts) if len(t.strip()) < MIN_TEXT_CHARS]
    if scanned:
        log(f"OCR: {path.name}, {len(scanned)} scanned page(s)")
        pdf = pdfium.PdfDocument(path)
        for i in scanned:
            texts[i] = ocr_image(pdf[i].render(scale=RENDER_SCALE).to_pil())
        pdf.close()
    return texts
