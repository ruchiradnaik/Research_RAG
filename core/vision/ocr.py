from __future__ import annotations

import os
from pathlib import Path

from utils.helpers import normalize_text
from utils.logger import get_logger


LOGGER = get_logger(__name__)

try:
    import pytesseract
    from PIL import Image
    from pytesseract import TesseractNotFoundError
except ImportError:  # pragma: no cover - optional dependency fallback
    pytesseract = None
    Image = None

    class TesseractNotFoundError(RuntimeError):
        pass


class TesseractOCREngine:
    def __init__(
        self,
        enabled: bool = True,
        tesseract_cmd: str | None = None,
        tessdata_prefix: str | None = None,
    ) -> None:
        self.enabled = enabled
        self.available = bool(pytesseract and Image)

        if self.available and tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

        if tessdata_prefix:
            os.environ["TESSDATA_PREFIX"] = tessdata_prefix

    def extract_text(self, image_path: str | Path) -> str:
        if not self.enabled or not self.available:
            return ""

        try:
            with Image.open(image_path) as image:
                text = pytesseract.image_to_string(image)
        except TesseractNotFoundError:
            LOGGER.warning("Tesseract OCR binary is not installed or not on PATH; skipping OCR.")
            self.available = False
            return ""
        except Exception as exc:  # pragma: no cover - defensive runtime fallback
            LOGGER.warning("OCR failed for %s: %s", image_path, exc)
            return ""

        return normalize_text(text)
