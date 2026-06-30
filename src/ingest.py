"""
Ingestion & Chunking Pipeline for contract PDFs.
Handles tables, multi-page clauses, and cross-references.
"""
import re
import pdfplumber
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str          # e.g. "body", "schedule_a", "schedule_b"
    page_start: int
    page_end: int
    section: Optional[str] = None
    chunk_type: str = "text"  # text | table | heading


def extract_chunks(pdf_path: str) -> List[Chunk]:
    """
    Semantically chunk a contract PDF.
    Strategy:
      - Parse text page by page with pdfplumber (preserves layout)
      - Detect tables separately and emit them as table chunks
      - Group text by section headings to avoid splitting mid-clause
      - Slide a small overlap window across long sections
    """
    chunks: List[Chunk] = []
    chunk_counter = 0

    def make_id():
        nonlocal chunk_counter
        chunk_counter += 1
        return f"chunk_{chunk_counter:04d}"

    # Heading pattern: numbered sections, schedules, recitals
    heading_re = re.compile(
        r"^(\d+\.\d*|SCHEDULE [A-Z]|[A-Z]{3,}(?:\s+[A-Z]+)*)\b",
        re.MULTILINE,
    )

    # Accumulate text per logical section across pages
    current_section: Optional[str] = None
    current_source: str = "body"
    current_text_lines: List[str] = []
    current_page_start: int = 1

    def flush_text(page_end: int):
        nonlocal current_text_lines, current_section, current_source, current_page_start
        if not current_text_lines:
            return
        text = "\n".join(current_text_lines).strip()
        if len(text) < 30:
            current_text_lines = []
            return
        # Split into ~800-char windows with 150-char overlap for long sections
        window, overlap = 800, 150
        if len(text) <= window:
            chunks.append(Chunk(
                chunk_id=make_id(),
                text=text,
                source=current_source,
                page_start=current_page_start,
                page_end=page_end,
                section=current_section,
                chunk_type="text",
            ))
        else:
            start = 0
            while start < len(text):
                end = min(start + window, len(text))
                chunks.append(Chunk(
                    chunk_id=make_id(),
                    text=text[start:end],
                    source=current_source,
                    page_start=current_page_start,
                    page_end=page_end,
                    section=current_section,
                    chunk_type="text",
                ))
                start += window - overlap
        current_text_lines = []
        current_page_start = page_end + 1

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):

            # --- Detect source (body vs schedules) ---
            header = (page.extract_text() or "")[:200]
            if "SCHEDULE A" in header or "STATEMENT OF WORK" in header:
                current_source = "schedule_a"
            elif "SCHEDULE B" in header or "MANAGED SERVICES" in header:
                current_source = "schedule_b"

            # --- Extract tables first (pdfplumber is good at this) ---
            tables = page.extract_tables()
            for t_idx, table in enumerate(tables):
                if not table:
                    continue
                rows = []
                for row in table:
                    cells = [str(c).strip() if c else "" for c in row]
                    rows.append(" | ".join(cells))
                table_text = "\n".join(rows)
                chunks.append(Chunk(
                    chunk_id=make_id(),
                    text=table_text,
                    source=current_source,
                    page_start=page_num,
                    page_end=page_num,
                    section=current_section,
                    chunk_type="table",
                ))

            # --- Extract text (minus table bounding boxes to avoid duplication) ---
            # Filter out table bboxes
            table_bboxes = [t.bbox for t in page.find_tables()] if hasattr(page, "find_tables") else []
            
            # Get words outside tables
            words = page.extract_words()
            filtered_words = []
            for w in words:
                in_table = any(
                    w["x0"] >= bbox[0] and w["top"] >= bbox[1]
                    and w["x1"] <= bbox[2] and w["bottom"] <= bbox[3]
                    for bbox in table_bboxes
                )
                if not in_table:
                    filtered_words.append(w["text"])

            page_text = " ".join(filtered_words)

            # Split by lines (approximate) for heading detection
            raw_lines = (page.extract_text() or "").split("\n")

            for line in raw_lines:
                stripped = line.strip()
                if not stripped:
                    continue

                # Detect section headings
                if heading_re.match(stripped) and len(stripped) < 120:
                    # Flush previous section
                    flush_text(page_num)
                    current_section = stripped[:80]
                    current_page_start = page_num
                    current_text_lines.append(stripped)
                else:
                    current_text_lines.append(stripped)

        flush_text(len(pdf.pages))

    return chunks


if __name__ == "__main__":
    import sys, json
    path = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/Track1_Sample_Contract__1_.pdf"
    chunks = extract_chunks(path)
    print(f"Total chunks: {len(chunks)}")
    for c in chunks[:5]:
        print(f"\n[{c.chunk_id}] type={c.chunk_type} src={c.source} sec={c.section}")
        print(c.text[:200])
