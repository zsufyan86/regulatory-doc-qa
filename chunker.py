"""
chunker.py — Structure-aware chunking for regulatory PDFs.

Splits the document along its own numbered section headings (1., 1.1,
2.1.7.1 ...) and keeps section number + title + pages on every chunk as
metadata, which is what makes verifiable citations possible.

Hardened against three real PDF quirks a naive regex gets wrong:
  1. Numbered LIST items ("1. If the submission includes...") that look like
     headings -> rejected by requiring a short Title-Case title.
  2. Table-of-contents lines ("Objectives ...... 4") -> skipped by starting
     at the real body and dropping dot-leader lines.
  3. Split words from bad spacing ("inte nded") -> repaired in titles.

Usage:  python chunker.py path/to/guideline.pdf
Output: chunks.json
"""

import json
import re
import sys

from pypdf import PdfReader

HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-Z][A-Za-z][^\n]{1,58})$")

LIST_ITEM_MARKERS = (
    " the ", " a ", " an ", " is ", " are ", " if ", " of ", " to ", " that ",
    " includes", " should", " change", " failure", " drug", "submission",
)

MAX_CHARS = 1800
OVERLAP_PARAS = 1


def repair_spacing(text):
    return re.sub(r"([a-z]{2,})\s(nded|en|ce|ty|tion|ing|ed)\b", r"\1\2", text)


def is_real_heading(section, title):
    low = " " + title.lower() + " "
    if "...." in title or re.search(r"\.\s*\.\s*\.", title):
        return False
    if re.search(r"\s\d{1,3}$", title) and section.count(".") <= 1 and len(title.split()) <= 6:
        return False
    if any(m in low for m in LIST_ITEM_MARKERS) and len(title.split()) > 4:
        return False
    if "," in title and section.count(".") == 0:
        return False
    return True


def extract_lines_with_pages(pdf_path):
    reader = PdfReader(pdf_path)
    lines = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for line in text.split("\n"):
            lines.append((line.rstrip(), page_num))
    return lines


def find_body_start(lines):
    seen_toc = False
    for i, (line, _) in enumerate(lines):
        if "TABLE OF CONTENTS" in line.upper():
            seen_toc = True
        if seen_toc and re.match(r"^\s*1\.?\s+INTRODUCTION\s*$", line):
            return i
    return 0


def split_into_sections(lines):
    sections = []
    current = {"section": "0", "title": "Front matter", "pages": set(), "lines": []}
    for line, page in lines:
        m = HEADING_RE.match(line)
        if m and is_real_heading(m.group(1), m.group(2).strip()):
            if current["lines"]:
                sections.append(current)
            current = {"section": m.group(1),
                       "title": repair_spacing(m.group(2).strip()),
                       "pages": {page}, "lines": []}
        else:
            if line.strip():
                current["lines"].append(line)
                current["pages"].add(page)
    if current["lines"]:
        sections.append(current)
    return sections


def sub_split(section):
    text = "\n".join(section["lines"])
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n(?=\s{2,})", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text]
    chunks, buf, size = [], [], 0
    for para in paragraphs:
        if size + len(para) > MAX_CHARS and buf:
            chunks.append("\n\n".join(buf))
            buf = buf[-OVERLAP_PARAS:]
            size = sum(len(p) for p in buf)
        buf.append(para)
        size += len(para)
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def main(pdf_path):
    lines = extract_lines_with_pages(pdf_path)
    start = find_body_start(lines)
    body = lines[start:] if start else lines
    sections = split_into_sections(body)

    out = []
    for sec in sections:
        pages = f"{min(sec['pages'])}-{max(sec['pages'])}" if sec["pages"] else "?"
        for i, chunk_text in enumerate(sub_split(sec)):
            out.append({"id": f"{sec['section']}#{i}", "section": sec["section"],
                        "title": sec["title"], "pages": pages, "text": chunk_text})

    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"Sections found: {len(sections)}")
    print(f"Chunks written: {len(out)} -> chunks.json")
    print("Section map:")
    for sec in sections:
        print(f"  {sec['section']:<9} {sec['title'][:60]}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python chunker.py <guideline.pdf>")
        sys.exit(1)
    main(sys.argv[1])