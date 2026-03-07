"""
PDF text extraction and document chunking.

Loads PDF files from a directory, extracts clean text, and splits it into
overlapping chunks suitable for both tokenizer training and RAG retrieval.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional


@dataclass
class DocumentChunk:
    """A single chunk of text from a source document."""

    text: str
    source: str       # file name
    page: int         # page number (1-based)
    chunk_id: int     # sequential chunk index within the document


def _clean_text(raw: str) -> str:
    """
    Normalise raw PDF text:
      - Remove null bytes and control characters.
      - Collapse runs of whitespace (while preserving paragraph breaks).
      - Strip leading/trailing whitespace.
    """
    # Remove null bytes and most control characters except \n
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw)
    # Collapse multiple spaces on a single line
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse more than two consecutive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(pdf_path: str) -> List[tuple]:
    """
    Extract (page_number, text) tuples from a PDF file.

    Requires the `pymupdf` package (imported as `fitz`).
    Falls back gracefully if a page cannot be read.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of (page_number, cleaned_text) tuples (1-based page numbers).
    """
    try:
        import fitz  # type: ignore  # pymupdf
    except ImportError as exc:
        raise ImportError(
            "pymupdf is required for PDF loading. "
            "Install it with: pip install pymupdf"
        ) from exc

    pages: List[tuple] = []
    try:
        doc = fitz.open(pdf_path)
        for page_num, page in enumerate(doc, start=1):
            try:
                raw = page.get_text("text")
                cleaned = _clean_text(raw)
                if cleaned:
                    pages.append((page_num, cleaned))
            except Exception:
                continue
        doc.close()
    except Exception as exc:
        print(f"Warning: could not read {pdf_path}: {exc}")

    return pages


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[str]:
    """
    Split *text* into overlapping chunks of roughly *chunk_size* characters.

    Attempts to break at sentence/paragraph boundaries when possible.

    Args:
        text:       Input text.
        chunk_size: Target character count per chunk.
        overlap:    Number of characters to repeat between adjacent chunks.

    Returns:
        List of text chunks.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunks.append(text[start:].strip())
            break

        # Try to snap to a sentence boundary (". ", "? ", "! ")
        snap = max(
            text.rfind(". ", start, end),
            text.rfind("? ", start, end),
            text.rfind("! ", start, end),
            text.rfind("\n\n", start, end),
        )
        if snap != -1 and snap > start + chunk_size // 2:
            end = snap + 1  # include the punctuation

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


def load_pdfs_from_directory(
    directory: str,
    chunk_size: int = 512,
    overlap: int = 64,
    verbose: bool = True,
) -> List[DocumentChunk]:
    """
    Recursively load all PDFs from *directory* and return a flat list of
    :class:`DocumentChunk` objects.

    Args:
        directory:  Path to a folder containing PDF files.
        chunk_size: Target character count per chunk.
        overlap:    Overlap between adjacent chunks.
        verbose:    Print progress to stdout.

    Returns:
        List of DocumentChunk objects.
    """
    pdf_dir = Path(directory)
    if not pdf_dir.is_dir():
        raise ValueError(f"Not a directory: {directory}")

    pdf_files = sorted(pdf_dir.rglob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF files found in {directory}")

    if verbose:
        print(f"Found {len(pdf_files)} PDF file(s) in {directory}")

    all_chunks: List[DocumentChunk] = []

    for pdf_path in pdf_files:
        if verbose:
            print(f"  Loading {pdf_path.name} ...", end=" ", flush=True)

        pages = extract_text_from_pdf(str(pdf_path))
        doc_chunks: List[DocumentChunk] = []
        chunk_id = 0

        for page_num, page_text in pages:
            for chunk_text_part in chunk_text(page_text, chunk_size, overlap):
                doc_chunks.append(
                    DocumentChunk(
                        text=chunk_text_part,
                        source=pdf_path.name,
                        page=page_num,
                        chunk_id=chunk_id,
                    )
                )
                chunk_id += 1

        all_chunks.extend(doc_chunks)
        if verbose:
            print(f"{len(doc_chunks)} chunks")

    if verbose:
        total_chars = sum(len(c.text) for c in all_chunks)
        print(
            f"\nTotal: {len(all_chunks):,} chunks, "
            f"{total_chars:,} characters across {len(pdf_files)} PDF(s)"
        )

    return all_chunks


def chunks_to_texts(chunks: List[DocumentChunk]) -> List[str]:
    """Extract plain text strings from a list of DocumentChunk objects."""
    return [c.text for c in chunks]
