"""Streaming O(1) RAM Corpus B builder for tinixai/ocr_annual_financials/ocr_results (ADR-002)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

_PAGE_SPLIT_RE = re.compile(r"(?m)^=+\s*PAGE\s+(\d+)\s*=+\s*$")
_TABLE_BLOCK_RE = re.compile(r"(<table>.*?</table>)", re.IGNORECASE | re.DOTALL)
_DEFAULT_MAX_CHARS = 2400


def parse_extracted_pages(raw_text: str) -> Iterator[tuple[int, str]]:
    """Yield `(page_num, page_text)` lazily from `*_extracted.txt` content."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_PAGE_SPLIT_RE.finditer(normalized))
    if not matches:
        stripped = normalized.strip()
        if stripped:
            yield 1, stripped
        return

    for idx, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(normalized)
        body = normalized[start:end].strip()
        if body:
            yield page_num, body


def table_aware_chunk_page(
    page_text: str,
    *,
    max_chars: int = _DEFAULT_MAX_CHARS,
) -> list[tuple[str, bool]]:
    """Split a page into `(chunk_text, has_table)` WITHOUT severing `<table>...</table>` blocks."""
    parts = _TABLE_BLOCK_RE.split(page_text)
    segments: list[tuple[str, bool]] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        is_table = cleaned.lower().startswith("<table>") and cleaned.lower().endswith("</table>")
        segments.append((cleaned, is_table))

    chunks: list[tuple[str, bool]] = []
    buf: list[str] = []
    buf_len = 0
    buf_has_table = False

    def flush() -> None:
        nonlocal buf, buf_len, buf_has_table
        if buf:
            chunks.append(("\n\n".join(buf), buf_has_table))
            buf = []
            buf_len = 0
            buf_has_table = False

    for seg_text, is_table in segments:
        if is_table:
            # Attach short preceding heading (<= 250 chars) with the intact table
            if buf and buf_len <= 250 and not buf_has_table:
                buf.append(seg_text)
                buf_has_table = True
                flush()
            else:
                flush()
                chunks.append((seg_text, True))
            continue

        # Prose segment: split by paragraphs if needed
        for para in (p.strip() for p in seg_text.split("\n\n") if p.strip()):
            if buf and buf_len + len(para) + 2 > max_chars:
                flush()
            if len(para) > max_chars:
                flush()
                for offset in range(0, len(para), max_chars):
                    chunks.append((para[offset : offset + max_chars], False))
            else:
                buf.append(para)
                buf_len += len(para) + 2

    flush()
    return chunks


def _download_with_retry(repo_id: str, filename: str) -> Path:
    delay = 1.5
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
        except (HfHubHTTPError, OSError) as exc:
            last_err = exc
            if attempt == 3:
                break
            time.sleep(delay)
            delay *= 2.0
    raise RuntimeError(f"Failed downloading {repo_id}/{filename}: {last_err}")


def iter_ocr_files_selectively(
    *,
    repo_id: str = "tinixai/ocr_annual_financials",
    tickers: Iterable[str] | None = None,
) -> Iterator[tuple[str, int, str, str]]:
    """Enumerate `(ticker, fiscal_year, doc_id, repo_file_path)` without full repo download."""
    api = HfApi()
    if tickers is None:
        ticker_entries = api.list_repo_tree(
            repo_id=repo_id,
            path_in_repo="ocr_results",
            repo_type="dataset",
            recursive=False,
        )
        ticker_names = sorted(
            e.path.split("/")[-1]
            for e in ticker_entries
            if getattr(e, "path", "").startswith("ocr_results/")
        )
    else:
        ticker_names = sorted({t.strip().upper() for t in tickers if t.strip()})

    for ticker in ticker_names:
        try:
            files = api.list_repo_tree(
                repo_id=repo_id,
                path_in_repo=f"ocr_results/{ticker}",
                repo_type="dataset",
                recursive=True,
            )
        except Exception:
            continue
        txt_paths = sorted(
            e.path
            for e in files
            if getattr(e, "path", "").endswith("_extracted.txt")
        )
        for path_str in txt_paths:
            parts = path_str.split("/")
            year_val = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
            doc_id = parts[3] if len(parts) > 3 else Path(path_str).stem
            yield ticker, year_val, doc_id, path_str


def prepare_corpus_b(
    *,
    mode: str,
    limit: int | None,
    output_path: Path,
    manifest_path: Path,
    tickers: Iterable[str] | None = None,
) -> dict[str, int | str]:
    """Stream Corpus B chunks in constant O(1) RAM to JSONL + manifest."""
    target_chunks = limit if limit is not None else (500 if mode == "smoke" else 120_000)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    docs_processed = 0
    tables_count = 0
    tickers_seen: set[str] = set()
    hasher = hashlib.sha256()

    with output_path.open("w", encoding="utf-8") as out_fh:
        for ticker, fiscal_year, doc_id, repo_file in iter_ocr_files_selectively(tickers=tickers):
            if written >= target_chunks:
                break
            local_txt = _download_with_retry("tinixai/ocr_annual_financials", repo_file)
            docs_processed += 1
            tickers_seen.add(ticker)

            raw_text = local_txt.read_text(encoding="utf-8", errors="replace")
            for page_num, page_text in parse_extracted_pages(raw_text):
                if written >= target_chunks:
                    break
                for chunk_idx, (chunk_text, has_table) in enumerate(
                    table_aware_chunk_page(page_text)
                ):
                    if written >= target_chunks:
                        break
                    rec = {
                        "chunk_id": f"{doc_id}_p{page_num}_c{chunk_idx}",
                        "doc_id": doc_id,
                        "ticker": ticker,
                        "fiscal_year": fiscal_year,
                        "page_num": page_num,
                        "chunk_index": chunk_idx,
                        "pipeline_type": "ocr",
                        "has_table": has_table,
                        "statement_type": "other",
                        "text_markdown": chunk_text,
                    }
                    line = json.dumps(rec, ensure_ascii=False) + "\n"
                    out_fh.write(line)
                    hasher.update(line.encode("utf-8"))
                    written += 1
                    if has_table:
                        tables_count += 1

    manifest = {
        "mode": mode,
        "corpus": "corpus_b_scale",
        "source": "tinixai/ocr_annual_financials/ocr_results",
        "chunk_count": written,
        "docs_processed": docs_processed,
        "ticker_count": len(tickers_seen),
        "table_chunks_count": tables_count,
        "chunks_path": str(output_path),
        "content_sha256": hasher.hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "chunk_count": written,
        "docs_processed": docs_processed,
        "ticker_count": len(tickers_seen),
        "table_chunks_count": tables_count,
        "content_sha256": str(manifest["content_sha256"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream Corpus B chunks from tinixai/ocr_annual_financials (O(1) RAM)."
    )
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/corpus_b_chunks.jsonl"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/splits/corpus_b_100k_manifest.json"),
    )
    parser.add_argument(
        "--tickers", type=str, default=None, help="Optional comma-separated tickers"
    )
    args = parser.parse_args()

    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()] if args.tickers else None
    stats = prepare_corpus_b(
        mode=args.mode,
        limit=args.limit,
        output_path=args.output,
        manifest_path=args.manifest,
        tickers=tickers,
    )
    print(f"Prepared Corpus B ({args.mode}): {stats}")


if __name__ == "__main__":
    main()
