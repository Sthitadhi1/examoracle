"""
Text extraction with OCR for scanned material.

Typed PDFs already contain text, so pypdf reads it directly (fast, exact).
Scanned PDFs and phone photos contain only pictures of text: for those pages
the image is rendered and read with OCR (RapidOCR, which runs on the CPU and
needs no separate install).

    page_texts("papers/dbms_2021.pdf")   -> ["text of page 1", "text of page 2", ...]
"""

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


def list_files(folder: Path):
    """Every PDF or image in the folder, in name order."""
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in SUPPORTED_TYPES)


@lru_cache(maxsize=1)
def ocr_engine():
    """Load the OCR models once, and only when a scanned page actually needs them."""
    from rapidocr import RapidOCR
    return RapidOCR(params={"Global.log_level": "critical"})


def ocr_image(image: Image.Image) -> str:
    result = ocr_engine()(np.array(image.convert("RGB")))
    return "\n".join(result.txts or [])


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
