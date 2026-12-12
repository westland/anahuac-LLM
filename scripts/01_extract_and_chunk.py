#!/usr/bin/env python3
"""
Step 1: Lossless PDF Extraction & Provenance-Tagged Semantic Chunking
for Global Innovation Management (3rd Edition, EN) and
Gestión Global de la Innovación (3.ª edición, ES) by J. Christopher Westland.

Produces:
  - corpus/chapters_en.json
  - corpus/chapters_es.json
  - corpus/pages_all.jsonl       (100% of all 632 pages, for exact Citation-RAG)
  - corpus/chunks_all.jsonl      (semantic chunks for synthetic Q&A & Citation-RAG)
  - corpus/extraction_manifest.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"

BOOKS = [
    {
        "book_id": "gim_3e_en",
        "lang": "en",
        "title": "Global Innovation Management (3rd Edition)",
        "short_cite": "GIM 3e (EN)",
        "pdf_path": ROOT / "Global_Innovation_Management_3e.pdf",
        "running_header_re": re.compile(
            r"^Global Innovation Management\s*\(3rd Edition\)$", re.I
        ),
        "chapter_header_re": re.compile(
            r"^(Chapter\s+\d+:|Preface to the Third Edition|PART\s+\d+|CAPSTONE)",
            re.I,
        ),
        "ref_marker_re": re.compile(r"^(Further Reading|References)\s*$", re.I),
        "case_marker_re": re.compile(
            r"^(COMPREHENSIVE CASE STUDY|CAPSTONE CASE STUDY|CASE STUDY\b)"
        ),
        "workout_marker_re": re.compile(
            r"^(CHAPTER\s+\d+\s+INNOVATION\s+WORKOUT|INNOVATION\s+WORKOUT|CAPSTONE\s+WORKOUT)"
        ),
        "summary_marker_re": re.compile(
            r"^(Chapter Summary|Summary and Key Takeaways|Key Takeaways|Chapter \d+ Summary)\b"
        ),
        "body_start_pdf_page": 7,  # PDF page 7 = Book page 1
        "page_offset": 6,
    },
    {
        "book_id": "gim_3e_es",
        "lang": "es",
        "title": "Gestión Global de la Innovación (3.ª edición)",
        "short_cite": "GGI 3e (ES)",
        "pdf_path": ROOT / "Gestion_Global_de_la_Innovacion_3e.pdf",
        "running_header_re": re.compile(
            r"^Gesti[oó]n Global de la Innovaci[oó]n\s*\(3\.ª edici[oó]n\)$", re.I
        ),
        "chapter_header_re": re.compile(
            r"^(Cap[ií]tulo\s+\d+:|Prefacio a la tercera edici[oó]n|PARTE\s+\d+|CAP[IÍ]TULO INTEGRADOR)",
            re.I,
        ),
        "ref_marker_re": re.compile(
            r"^(Lecturas recomendadas|Referencias|Bibliograf[ií]a)\s*$", re.I
        ),
        "case_marker_re": re.compile(
            r"^(ESTUDIO DE CASO INTEGRAL|ESTUDIO DE CASO|CASO DE ESTUDIO INTEGRAL|CASO DE ESTUDIO\b)"
        ),
        "workout_marker_re": re.compile(
            r"^(TALLER PR[AÁ]CTICO DE INNOVACI[OÓ]N|TALLER DE INNOVACI[OÓ]N|TALLER INTEGRADOR)"
        ),
        "summary_marker_re": re.compile(
            r"^(Resumen del cap[ií]tulo|Resumen y puntos clave|Puntos clave del cap[ií]tulo)\b"
        ),
        "body_start_pdf_page": 8,  # PDF page 8 = Book page 1
        "page_offset": 7,
    },
]

ROMAN_RE = re.compile(r"^[ivxlcdm]+$", re.I)
ARABIC_RE = re.compile(r"^\d{1,3}$")


def clean_page_text(raw_text: str, book_cfg: dict[str, Any], pdf_page: int) -> tuple[str, str]:
    """Strip running header/footer and return (clean_text, book_page_label)."""
    lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    # Trim leading/trailing blank lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    # Default book page label
    if pdf_page >= book_cfg["body_start_pdf_page"]:
        book_page_label = str(pdf_page - book_cfg["page_offset"])
    else:
        book_page_label = f"front-{pdf_page}"

    # Inspect bottom line for standalone page number (Arabic or Roman)
    if lines:
        last = lines[-1].strip()
        if ARABIC_RE.match(last) and pdf_page >= book_cfg["body_start_pdf_page"]:
            book_page_label = last
            lines.pop()
        elif ROMAN_RE.match(last) and pdf_page < book_cfg["body_start_pdf_page"]:
            book_page_label = last.lower()
            lines.pop()

    # Strip top running header (2 lines on normal interior pages)
    if lines and book_cfg["running_header_re"].match(lines[0].strip()):
        lines.pop(0)
        if lines and book_cfg["chapter_header_re"].match(lines[0].strip()):
            lines.pop(0)

    # Re-trim blank edges
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    # Reconstruct paragraphs carefully & fix line-wrap hyphenation
    cleaned_lines: list[str] = []
    for ln in lines:
        s = ln.rstrip()
        # Normalize non-breaking spaces and excessive inline spaces
        s = s.replace("\u00a0", " ").replace("\u200b", "")
        cleaned_lines.append(s)

    text = "\n".join(cleaned_lines)
    # De-hyphenate words split across PDF line wraps (e.g. "innova-\ntion" -> "innovation")
    text = re.sub(r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,})-\n([a-záéíóúüñ]{2,})", r"\1\2", text)
    # Collapse 3+ consecutive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), book_page_label


def parse_chapter_num(title: str) -> int:
    m = re.search(r"(?:Chapter|Cap[ií]tulo)\s+(\d+)", title, re.I)
    if m:
        return int(m.group(1))
    if re.search(r"Preface|Prefacio", title, re.I):
        return 0
    return -1


def detect_section_state(
    text: str, current_state: str, book_cfg: dict[str, Any]
) -> str:
    """Track whether we are inside body, workout, case_study, summary, or references."""
    for ln in text.splitlines():
        ls = ln.strip()
        if not ls:
            continue
        if book_cfg["ref_marker_re"].match(ls):
            return "references"
        if book_cfg["case_marker_re"].match(ls) and len(ls) < 120:
            return "case_study"
        if book_cfg["workout_marker_re"].match(ls) and len(ls) < 120:
            return "workout"
        if book_cfg["summary_marker_re"].match(ls) and len(ls) < 120:
            return "summary_questions"
    return current_state


def split_page_at_references(
    text: str, book_cfg: dict[str, Any]
) -> tuple[str, str]:
    """If 'Further Reading' / 'Lecturas recomendadas' starts mid-page, split cleanly."""
    lines = text.splitlines()
    for idx, ln in enumerate(lines):
        if book_cfg["ref_marker_re"].match(ln.strip()):
            before = "\n".join(lines[:idx]).strip()
            after = "\n".join(lines[idx:]).strip()
            return before, after
    return text, ""


def chunk_chapter_pages(
    pages: list[dict[str, Any]],
    chapter_meta: dict[str, Any],
    book_cfg: dict[str, Any],
    target_words: int = 750,
    max_words: int = 980,
    min_words: int = 260,
) -> list[dict[str, Any]]:
    """
    Create coherent semantic chunks within a chapter, keeping references separate
    and tagging each chunk with exact book/PDF page spans and content type.
    """
    lang = book_cfg["lang"]
    book_id = book_cfg["book_id"]
    ch_num = chapter_meta["chapter_num"]
    ch_title = chapter_meta["chapter_title"]

    # Partition pages into non-reference segments and reference segments
    content_segments: list[dict[str, Any]] = []
    ref_segments: list[dict[str, Any]] = []
    state = "preface" if ch_num == 0 else "body"

    for pg in pages:
        txt = pg["text"]
        if not txt.strip():
            continue
        if state == "references":
            ref_segments.append({**pg, "content_type": "references"})
            continue

        before_ref, after_ref = split_page_at_references(txt, book_cfg)
        if after_ref:
            if before_ref.strip():
                seg_state = detect_section_state(before_ref, state, book_cfg)
                content_segments.append(
                    {**pg, "text": before_ref, "content_type": seg_state}
                )
            ref_segments.append(
                {**pg, "text": after_ref, "content_type": "references"}
            )
            state = "references"
        else:
            state = detect_section_state(txt, state, book_cfg)
            content_segments.append({**pg, "text": txt, "content_type": state})

    chunks: list[dict[str, Any]] = []

    def emit_chunk(buf_items: list[dict[str, Any]], chunk_idx: int, ctype: str) -> None:
        if not buf_items:
            return
        combined = "\n\n".join(x["text"] for x in buf_items if x["text"].strip()).strip()
        if not combined:
            return
        words = len(combined.split())
        pdf_pages = [x["pdf_page"] for x in buf_items]
        book_pages = [x["book_page"] for x in buf_items]
        # Extract any box/table/figure labels present in this chunk
        boxes = sorted(
            set(
                re.findall(
                    r"(?:Box|Recuadro)\s+\d+\.\d+[^\n]{0,70}", combined, re.I
                )
            )
        )
        tables = sorted(
            set(
                re.findall(
                    r"(?:Table|Tabla)\s+\d+\.\d+[^\n]{0,70}", combined, re.I
                )
            )
        )
        chunks.append(
            {
                "chunk_id": f"{book_id}_ch{ch_num:02d}_{ctype}_{chunk_idx:03d}",
                "book_id": book_id,
                "book_title": book_cfg["title"],
                "short_cite": book_cfg["short_cite"],
                "lang": lang,
                "chapter_num": ch_num,
                "chapter_title": ch_title,
                "content_type": ctype,
                "for_lora_training": ctype != "references",
                "pdf_page_start": min(pdf_pages),
                "pdf_page_end": max(pdf_pages),
                "book_page_start": book_pages[0],
                "book_page_end": book_pages[-1],
                "word_count": words,
                "char_count": len(combined),
                "boxes": boxes[:6],
                "tables": tables[:6],
                "text": combined,
            }
        )

    # Accumulate content segments into ~target_words chunks, breaking cleanly at
    # major content_type transitions (e.g., body -> workout -> case_study)
    buf: list[dict[str, Any]] = []
    buf_words = 0
    buf_type = content_segments[0]["content_type"] if content_segments else "body"
    seq = 1

    for seg in content_segments:
        seg_words = len(seg["text"].split())
        seg_type = seg["content_type"]

        # Flush if content_type shifts (and buffer is non-trivial) OR exceeding max_words
        type_changed = buf and (seg_type != buf_type) and (buf_words >= min_words)
        too_big = buf and (buf_words + seg_words > max_words) and (buf_words >= min_words)

        if type_changed or too_big:
            emit_chunk(buf, seq, buf_type)
            seq += 1
            buf = [seg]
            buf_words = seg_words
            buf_type = seg_type
        else:
            if not buf:
                buf_type = seg_type
            buf.append(seg)
            buf_words += seg_words
            if buf_words >= target_words:
                emit_chunk(buf, seq, buf_type)
                seq += 1
                buf = []
                buf_words = 0

    if buf:
        # Merge a tiny trailing tail into previous chunk if same chapter and not references
        if (
            chunks
            and len(buf[0]["text"].split()) < min_words
            and buf_words < min_words
            and chunks[-1]["word_count"] + buf_words <= max_words + 220
            and chunks[-1]["content_type"] != "references"
        ):
            prev = chunks[-1]
            tail_txt = "\n\n".join(x["text"] for x in buf).strip()
            prev["text"] = prev["text"] + "\n\n" + tail_txt
            prev["pdf_page_end"] = max(prev["pdf_page_end"], max(x["pdf_page"] for x in buf))
            prev["book_page_end"] = buf[-1]["book_page"]
            prev["word_count"] = len(prev["text"].split())
            prev["char_count"] = len(prev["text"])
        else:
            emit_chunk(buf, seq, buf_type)
            seq += 1

    # Emit reference chunks (for Citation-RAG lookup, marked for_lora_training=False)
    if ref_segments:
        ref_buf: list[dict[str, Any]] = []
        ref_words = 0
        ref_seq = 1
        for seg in ref_segments:
            w = len(seg["text"].split())
            if ref_buf and ref_words + w > 900:
                emit_chunk(ref_buf, ref_seq, "references")
                ref_seq += 1
                ref_buf = [seg]
                ref_words = w
            else:
                ref_buf.append(seg)
                ref_words += w
        if ref_buf:
            emit_chunk(ref_buf, ref_seq, "references")

    return chunks


def extract_book(book_cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    doc = pymupdf.open(str(book_cfg["pdf_path"]))
    n_pages = len(doc)
    toc = doc.get_toc()  # list of [level, title, page_1based]

    # Build chapter spans from TOC (skip Cover p.1; capture Front Matter / Copyright pp.2-3 separately)
    chapters_spec: list[dict[str, Any]] = []
    for idx, (lvl, title, start_p) in enumerate(toc):
        end_p = toc[idx + 1][2] - 1 if idx + 1 < len(toc) else n_pages
        ch_num = parse_chapter_num(title)
        if ch_num == -1:
            # Cover + title + copyright pages (pp. 1..3)
            chapters_spec.append(
                {
                    "chapter_num": -1,
                    "chapter_title": title.strip(),
                    "pdf_page_start": start_p,
                    "pdf_page_end": end_p,
                }
            )
        else:
            chapters_spec.append(
                {
                    "chapter_num": ch_num,
                    "chapter_title": title.strip(),
                    "pdf_page_start": start_p,
                    "pdf_page_end": end_p,
                }
            )

    chapters_out: list[dict[str, Any]] = []
    pages_out: list[dict[str, Any]] = []
    chunks_out: list[dict[str, Any]] = []

    for spec in chapters_spec:
        ch_pages: list[dict[str, Any]] = []
        for pno in range(spec["pdf_page_start"], spec["pdf_page_end"] + 1):
            raw = doc[pno - 1].get_text("text")
            clean_txt, book_pg = clean_page_text(raw, book_cfg, pno)
            pg_obj = {
                "page_id": f"{book_cfg['book_id']}_p{pno:03d}",
                "book_id": book_cfg["book_id"],
                "book_title": book_cfg["title"],
                "short_cite": book_cfg["short_cite"],
                "lang": book_cfg["lang"],
                "chapter_num": spec["chapter_num"],
                "chapter_title": spec["chapter_title"],
                "pdf_page": pno,
                "book_page": book_pg,
                "word_count": len(clean_txt.split()),
                "text": clean_txt,
            }
            ch_pages.append(pg_obj)
            pages_out.append(pg_obj)

        full_text = "\n\n".join(p["text"] for p in ch_pages if p["text"].strip())
        ch_record = {
            "book_id": book_cfg["book_id"],
            "lang": book_cfg["lang"],
            "chapter_num": spec["chapter_num"],
            "chapter_title": spec["chapter_title"],
            "pdf_page_start": spec["pdf_page_start"],
            "pdf_page_end": spec["pdf_page_end"],
            "book_page_start": ch_pages[0]["book_page"] if ch_pages else "",
            "book_page_end": ch_pages[-1]["book_page"] if ch_pages else "",
            "page_count": len(ch_pages),
            "word_count": len(full_text.split()),
            "text": full_text,
        }
        chapters_out.append(ch_record)

        # Skip Cover/Title/Copyright/TOC for LoRA chunking; include Preface (ch 0) & Ch 1..14
        if spec["chapter_num"] >= 0:
            # Strip TOC page if bundled at end of Preface
            filtered_pages = [
                p
                for p in ch_pages
                if not re.match(
                    r"^(GLOBAL INNOVATION MANAGEMENT|GESTI[OÓ]N GLOBAL DE LA INNOVACI[OÓ]N)\s*[•·]",
                    p["text"].strip(),
                    re.I,
                )
            ]
            ch_chunks = chunk_chapter_pages(filtered_pages, spec, book_cfg)
            chunks_out.extend(ch_chunks)

    doc.close()
    return chapters_out, pages_out, chunks_out


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    all_pages: list[dict[str, Any]] = []
    all_chunks: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {"books": []}

    for book_cfg in BOOKS:
        chapters, pages, chunks = extract_book(book_cfg)
        out_ch = CORPUS_DIR / f"chapters_{book_cfg['lang']}.json"
        out_ch.write_text(
            json.dumps(chapters, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        all_pages.extend(pages)
        all_chunks.extend(chunks)

        train_chunks = [c for c in chunks if c["for_lora_training"]]
        ref_chunks = [c for c in chunks if not c["for_lora_training"]]
        by_type: dict[str, int] = {}
        for c in chunks:
            by_type[c["content_type"]] = by_type.get(c["content_type"], 0) + 1

        manifest["books"].append(
            {
                "book_id": book_cfg["book_id"],
                "lang": book_cfg["lang"],
                "title": book_cfg["title"],
                "pdf_file": book_cfg["pdf_path"].name,
                "total_pages": len(pages),
                "total_words": sum(p["word_count"] for p in pages),
                "chapters_extracted": len([c for c in chapters if c["chapter_num"] >= 0]),
                "total_chunks": len(chunks),
                "lora_training_chunks": len(train_chunks),
                "reference_chunks": len(ref_chunks),
                "chunks_by_type": by_type,
                "chapters": [
                    {
                        "chapter_num": c["chapter_num"],
                        "chapter_title": c["chapter_title"],
                        "pdf_pages": f"{c['pdf_page_start']}-{c['pdf_page_end']}",
                        "book_pages": f"{c['book_page_start']}-{c['book_page_end']}",
                        "word_count": c["word_count"],
                    }
                    for c in chapters
                    if c["chapter_num"] >= 0
                ],
            }
        )

    with (CORPUS_DIR / "pages_all.jsonl").open("w", encoding="utf-8") as f:
        for pg in all_pages:
            f.write(json.dumps(pg, ensure_ascii=False) + "\n")

    with (CORPUS_DIR / "chunks_all.jsonl").open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    manifest["totals"] = {
        "total_pages": len(all_pages),
        "total_chunks": len(all_chunks),
        "lora_training_chunks": sum(1 for c in all_chunks if c["for_lora_training"]),
        "reference_chunks": sum(1 for c in all_chunks if not c["for_lora_training"]),
        "total_words": sum(p["word_count"] for p in all_pages),
    }
    (CORPUS_DIR / "extraction_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== EXTRACTION COMPLETE ===")
    print(json.dumps(manifest["totals"], indent=2))
    for b in manifest["books"]:
        print(
            f"  {b['book_id']}: {b['total_pages']} pp, {b['total_words']:,} words, "
            f"{b['lora_training_chunks']} LoRA chunks + {b['reference_chunks']} ref chunks | types={b['chunks_by_type']}"
        )


if __name__ == "__main__":
    main()
