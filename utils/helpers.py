from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path


WHITESPACE_RE = re.compile(r"\s+")
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def compute_file_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while chunk := file_handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def compute_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def estimate_token_count(text: str) -> int:
    normalized = normalize_text(text)
    if not normalized:
        return 0
    return len(normalized.split())


def sanitize_filename(file_name: str) -> str:
    sanitized = SAFE_FILENAME_RE.sub("_", file_name).strip("._")
    return sanitized or "document.pdf"


def copy_to_directory(source_path: Path, destination_directory: Path, prefix: str) -> Path:
    ensure_directory(destination_directory)
    destination_name = f"{prefix}_{sanitize_filename(source_path.name)}"
    destination_path = destination_directory / destination_name

    if not destination_path.exists():
        shutil.copy2(source_path, destination_path)

    return destination_path
