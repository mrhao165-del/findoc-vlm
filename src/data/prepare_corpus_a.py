"""Corpus A builder (ADR-002): VietFinTab + CORD-v2 invoices + selective VN30 PDFs."""

from __future__ import annotations

import argparse
import html
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from datasets import load_dataset  # type: ignore[import-untyped]
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from PIL import Image

from src.contracts.api_cache import compute_file_sha256
from src.contracts.constants import IMAGE_DPI
from src.contracts.financial import (
    CurrencyUnit,
    FinancialExtraction,
    FinancialLineItem,
    ReportedTotals,
    StatementType,
)
from src.data.image_utils import render_pdf_pages, smart_resize_for_vlm, valid_cached_png_dims
from src.data.vietfintab_parser import canonicalize_ticker, reconstruct_vietfintab_sample
from src.eval.vn_number_normalizer import normalize_vi_text, normalize_vn_number

DEFAULT_VN30_PDF_TICKERS: tuple[str, ...] = (
    "VNM",
    "HPG",
    "FPT",
    "VCB",
    "MWG",
    "VIC",
    "GAS",
    "VND",
    "MBB",
    "TCB",
    "ACB",
    "VPB",
    "BID",
    "CTG",
    "STB",
    "VHM",
    "VRE",
    "MSN",
    "SSI",
    "SAB",
    "VJC",
    "PLX",
    "PNJ",
    "REE",
    "DGC",
    "POW",
    "BCM",
    "GVR",
    "SHB",
    "HDB",
)


def _is_permanent_hf_http_error(exc: Exception) -> bool:
    return (
        isinstance(exc, HfHubHTTPError)
        and exc.response is not None
        and exc.response.status_code in (400, 401, 403, 404)
    )


def _compute_backoff_seconds(exc: Exception, attempt: int) -> float:
    scale = float(1 << attempt)
    if (
        isinstance(exc, HfHubHTTPError)
        and exc.response is not None
        and exc.response.status_code == 429
    ):
        retry_after = exc.response.headers.get("Retry-After")
        if retry_after:
            try:
                parsed = float(retry_after)
                return max(5.0, min(120.0, parsed))
            except ValueError:
                pass
        return min(60.0, 10.0 * scale)
    if "429" in str(exc):
        return min(60.0, 10.0 * scale)
    return min(30.0, 1.5 * scale)


def _retry_hf_download(
    repo_id: str,
    filename: str,
    *,
    repo_type: str = "dataset",
    prefer_local_cache: bool = True,
    local_dir: Path | None = None,
) -> Path:
    if prefer_local_cache:
        if local_dir is not None:
            candidate = local_dir / filename
            if candidate.exists() and candidate.stat().st_size > 0:
                return candidate
        try:
            local = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                local_files_only=True,
            )
            return Path(local)
        except (LocalEntryNotFoundError, FileNotFoundError, OSError):
            pass

    last_err: Exception | None = None
    for attempt in range(7):
        try:
            kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "filename": filename,
                "repo_type": repo_type,
            }
            if local_dir is not None:
                local_dir.mkdir(parents=True, exist_ok=True)
                kwargs["local_dir"] = local_dir
            local = hf_hub_download(**kwargs)
            return Path(local)
        except Exception as exc:  # noqa: BLE001
            # Fail fast on permanent 4xx or Windows MAX_PATH (WinError 3 / 206)
            win_err = getattr(exc, "winerror", None)
            if _is_permanent_hf_http_error(exc) or win_err in (3, 206):
                raise
            last_err = exc
            if attempt == 6:
                break
            time.sleep(_compute_backoff_seconds(exc, attempt))
    raise RuntimeError(f"Failed downloading {repo_id}/{filename}: {last_err}")


def _retry_list_repo_tree(
    api: HfApi,
    *,
    repo_id: str,
    path_in_repo: str,
    recursive: bool,
) -> list[Any]:
    last_err: Exception | None = None
    for attempt in range(7):
        try:
            return list(
                api.list_repo_tree(
                    repo_id=repo_id,
                    path_in_repo=path_in_repo,
                    repo_type="dataset",
                    recursive=recursive,
                )
            )
        except Exception as exc:  # noqa: BLE001
            if _is_permanent_hf_http_error(exc):
                raise
            last_err = exc
            if attempt == 6:
                break
            time.sleep(_compute_backoff_seconds(exc, attempt))
    raise RuntimeError(f"Failed listing {repo_id}/{path_in_repo}: {last_err}")


def _save_resized_image(src_img: Image.Image, dest_path: Path) -> str:
    if valid_cached_png_dims(dest_path) is not None:
        return compute_file_sha256(dest_path)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    resized = smart_resize_for_vlm(src_img)
    tmp_path = dest_path.with_suffix(".png.tmp")
    resized.save(tmp_path, format="PNG", optimize=True)
    tmp_path.replace(dest_path)
    return compute_file_sha256(dest_path)


def _ingest_vietfintab(
    *,
    max_samples: int,
    images_dir: Path,
) -> list[dict[str, Any]]:
    meta_path = _retry_hf_download(
        "WuanHP/VietFinTab", "metadata.jsonl", prefer_local_cache=False
    )
    rows = [
        json.loads(line)
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labeled_rows = [r for r in rows if r.get("has_content_label")]

    # Round-robin across companies so small smoke runs still cover diverse tickers for splits
    by_company: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in labeled_rows:
        co = canonicalize_ticker(str(row.get("company", ""))) or "UNK"
        by_company[co].append(row)

    selected: list[dict[str, Any]] = []
    company_keys = sorted(by_company.keys())
    idx = 0
    while len(selected) < max_samples:
        progressed = False
        for co in company_keys:
            if idx < len(by_company[co]):
                selected.append(by_company[co][idx])
                progressed = True
                if len(selected) >= max_samples:
                    break
        if not progressed:
            break
        idx += 1

    def _process_single(row: dict[str, Any]) -> dict[str, Any]:
        rec_id = f"vietfintab_{row['id']}"
        ticker = canonicalize_ticker(str(row.get("company", "")))
        year_val = row.get("year")
        fiscal_year = int(year_val) if year_val is not None else None

        img_local = _retry_hf_download("WuanHP/VietFinTab", row["file_name"])
        xml_local = _retry_hf_download("WuanHP/VietFinTab", row["structure_file"])
        json_local = _retry_hf_download("WuanHP/VietFinTab", row["content_file"])

        with Image.open(img_local) as pil_img:
            out_png = images_dir / "vietfintab" / f"{row['id']}.png"
            img_sha = _save_resized_image(pil_img, out_png)

        xml_text = xml_local.read_text(encoding="utf-8")
        ocr_json = json.loads(json_local.read_text(encoding="utf-8"))
        table_html, extraction, complexity = reconstruct_vietfintab_sample(xml_text, ocr_json, row)

        return {
            "record_id": rec_id,
            "source": "WuanHP/VietFinTab",
            "company_ticker": ticker,
            "doc_id": f"{ticker}_{fiscal_year}_{row.get('quarter', 'CN')}",
            "fiscal_year": fiscal_year,
            "page_num": 1,
            "image_path": str(out_png),
            "image_sha256": img_sha,
            "table_complexity": complexity,
            "gt_html": table_html,
            "gt_extraction": extraction.model_dump(mode="json"),
        }

    records: list[dict[str, Any]] = []
    total_selected = len(selected)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_process_single, row) for row in selected]
        for done, fut in enumerate(as_completed(futures), start=1):
            records.append(fut.result())
            if done % 100 == 0 or done == total_selected:
                print(f"[VietFinTab] {done}/{total_selected} processed", flush=True)

    records.sort(key=lambda r: str(r["record_id"]))
    return records


def _cord_sample_to_record(
    *,
    idx: int,
    sample: dict[str, Any],
    images_dir: Path,
) -> dict[str, Any]:
    gt_wrapper = json.loads(sample["ground_truth"])
    gt_parse = gt_wrapper.get("gt_parse", {})

    raw_menu = gt_parse.get("menu", [])
    if isinstance(raw_menu, dict):
        menu_list: list[Any] = [raw_menu]
    elif isinstance(raw_menu, list):
        menu_list = raw_menu
    else:
        menu_list = []

    items: list[FinancialLineItem] = []
    for item in menu_list:
        if not isinstance(item, dict):
            continue
        name = str(item.get("nm") or "").strip()
        if not name:
            continue
        price_raw = item.get("price") or item.get("itemsubtotal") or item.get("unitprice")
        val = normalize_vn_number(str(price_raw) if price_raw is not None else None)
        items.append(
            FinancialLineItem(
                label_vi=name,
                label_norm=normalize_vi_text(name),
                period_label="receipt",
                value=val,
                is_total_row=False,
            )
        )

    sub_dict = gt_parse.get("sub_total", {})
    if not isinstance(sub_dict, dict):
        sub_dict = {}
    tot_dict = gt_parse.get("total", {})
    if not isinstance(tot_dict, dict):
        tot_dict = {}

    def _scalar_num(val: Any) -> float | None:
        if isinstance(val, (str, int, float)) and not isinstance(val, bool):
            return normalize_vn_number(val)
        return None

    subtotal_val = _scalar_num(sub_dict.get("subtotal_price"))
    tax_val = _scalar_num(sub_dict.get("tax_price"))
    total_val = _scalar_num(tot_dict.get("total_price"))

    extraction = FinancialExtraction(
        company_ticker=None,
        fiscal_year=None,
        fiscal_period="receipt",
        primary_period_label="receipt",
        statement_type=StatementType.INVOICE,
        currency_unit=CurrencyUnit.UNKNOWN,
        is_partial_table=(subtotal_val is None or tax_val is None or total_val is None),
        line_items=items,
        reported_totals=ReportedTotals(
            invoice_subtotal=subtotal_val,
            invoice_tax=tax_val,
            invoice_total=total_val,
        ),
    )

    rows_html = "".join(
        f"<tr><td>{html.escape(it.label_vi)}</td>"
        f"<td>{'' if it.value is None else it.value}</td></tr>"
        for it in items
    )
    table_html = (
        "<table><thead><tr><th>Item</th><th>Amount</th></tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
    )

    out_png = images_dir / "cord_v2" / f"cord_{idx:04d}.png"
    img_sha = _save_resized_image(sample["image"], out_png)

    return {
        "record_id": f"cord_v2_{idx:04d}",
        "source": "naver-clova-ix/cord-v2",
        "company_ticker": None,
        "doc_id": f"CORD_INVOICE_{idx:04d}",
        "fiscal_year": None,
        "page_num": 1,
        "image_path": str(out_png),
        "image_sha256": img_sha,
        "table_complexity": "simple",
        "gt_html": table_html,
        "gt_extraction": extraction.model_dump(mode="json"),
    }


def _ingest_cord_v2(*, max_samples: int, images_dir: Path) -> list[dict[str, Any]]:
    if max_samples <= 0:
        return []
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            ds = load_dataset("naver-clova-ix/cord-v2", split="train", streaming=True)
            records: list[dict[str, Any]] = []
            for idx, sample in enumerate(ds):
                if len(records) >= max_samples:
                    break
                records.append(
                    _cord_sample_to_record(idx=idx, sample=sample, images_dir=images_dir)
                )
                if len(records) % 100 == 0 or len(records) == max_samples:
                    print(f"[CORD-v2] {len(records)}/{max_samples} processed", flush=True)
            return records
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt == 2:
                break
            time.sleep(3.0 * float(1 << attempt))
    raise RuntimeError(f"Failed streaming naver-clova-ix/cord-v2: {last_err}")


def _ingest_tinixai_pdfs(
    *,
    tickers: tuple[str, ...],
    max_pdfs: int,
    max_pages_per_pdf: int,
    images_dir: Path,
) -> list[dict[str, Any]]:
    """Selectively list and download ONLY target VN30 PDFs (NEVER bulk-download ~194 GB repo)."""
    if max_pdfs <= 0:
        return []
    api = HfApi()
    records: list[dict[str, Any]] = []
    pdfs_fetched = 0

    for ticker in tickers:
        if pdfs_fetched >= max_pdfs:
            break
        try:
            year_entries = _retry_list_repo_tree(
                api,
                repo_id="tinixai/ocr_annual_financials",
                path_in_repo=f"pdf_files/{ticker}",
                recursive=False,
            )
        except Exception:
            continue
        # Prefer latest available year first
        year_paths = sorted(
            [
                e.path
                for e in year_entries
                if getattr(e, "path", "").startswith(f"pdf_files/{ticker}/")
            ],
            reverse=True,
        )
        for y_path in year_paths:
            if pdfs_fetched >= max_pdfs:
                break
            file_entries = _retry_list_repo_tree(
                api,
                repo_id="tinixai/ocr_annual_financials",
                path_in_repo=y_path,
                recursive=True,
            )
            pdf_paths = [
                e.path for e in file_entries if getattr(e, "path", "").lower().endswith(".pdf")
            ]
            if not pdf_paths:
                continue
            chosen_pdf = pdf_paths[0]
            pdf_local_dir = images_dir.parent / "hf_pdfs"
            local_pdf = _retry_hf_download(
                "tinixai/ocr_annual_financials",
                chosen_pdf,
                local_dir=pdf_local_dir,
            )
            year_str = y_path.rstrip("/").split("/")[-1]
            fiscal_year = int(year_str) if year_str.isdigit() else None
            doc_id = Path(chosen_pdf).stem

            pages = render_pdf_pages(
                local_pdf,
                images_dir / "tinixai_pdfs" / ticker,
                dpi=IMAGE_DPI,
                max_pages=max_pages_per_pdf,
                prefix=doc_id,
            )
            for p in pages:
                records.append(
                    {
                        "record_id": f"pdf_{doc_id}_p{p['page_num']:04d}",
                        "source": "tinixai/ocr_annual_financials/pdf_files",
                        "company_ticker": ticker,
                        "doc_id": doc_id,
                        "fiscal_year": fiscal_year,
                        "page_num": p["page_num"],
                        "image_path": str(p["image_path"]),
                        "image_sha256": p["image_sha256"],
                        "table_complexity": "nested_or_scanned",
                        "gt_html": None,
                        "gt_extraction": None,
                    }
                )
            pdfs_fetched += 1
            if pdfs_fetched % 5 == 0 or pdfs_fetched == max_pdfs:
                print(
                    f"[tinixai_pdfs] {pdfs_fetched}/{max_pdfs} PDFs ({len(records)} pages)",
                    flush=True,
                )
            break  # 1 latest PDF per ticker for diverse ticker coverage

    return records


def prepare_corpus_a(
    *,
    mode: str,
    limit: int | None,
    output_path: Path,
    images_dir: Path,
    sources: set[str],
) -> list[dict[str, Any]]:
    """Build Corpus A JSONL from ungated public sources (ADR-002)."""
    if mode == "smoke":
        total_limit = limit if limit is not None else 100
        vft_quota = max(1, int(total_limit * 0.75)) if "vietfintab" in sources else 0
        cord_quota = max(1, int(total_limit * 0.20)) if "cord" in sources else 0
        pdf_pages_budget = (
            max(0, total_limit - vft_quota - cord_quota) if "tinixai_pdfs" in sources else 0
        )
        max_pdfs = min(3, max(1, pdf_pages_budget // 2)) if pdf_pages_budget > 0 else 0
        pages_per_pdf = 2
    else:
        vft_quota = limit if limit is not None else 1000
        cord_quota = 400 if "cord" in sources else 0
        max_pdfs = 30 if "tinixai_pdfs" in sources else 0
        pages_per_pdf = 40

    all_records: list[dict[str, Any]] = []
    if "vietfintab" in sources and vft_quota > 0:
        all_records.extend(_ingest_vietfintab(max_samples=vft_quota, images_dir=images_dir))
    if "cord" in sources and cord_quota > 0:
        all_records.extend(_ingest_cord_v2(max_samples=cord_quota, images_dir=images_dir))
    if "tinixai_pdfs" in sources and max_pdfs > 0:
        all_records.extend(
            _ingest_tinixai_pdfs(
                tickers=DEFAULT_VN30_PDF_TICKERS,
                max_pdfs=max_pdfs,
                max_pages_per_pdf=pages_per_pdf,
                images_dir=images_dir,
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Corpus A multimodal records (ADR-002).")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/interim/corpus_a_records.jsonl"),
    )
    parser.add_argument("--images-dir", type=Path, default=Path("data/interim/corpus_a_images"))
    parser.add_argument("--sources", type=str, default="vietfintab,cord,tinixai_pdfs")
    args = parser.parse_args()

    sources = {s.strip().lower() for s in args.sources.split(",") if s.strip()}
    records = prepare_corpus_a(
        mode=args.mode,
        limit=args.limit,
        output_path=args.output,
        images_dir=args.images_dir,
        sources=sources,
    )
    labeled = sum(1 for r in records if r.get("gt_extraction") is not None)
    print(
        f"Prepared Corpus A ({args.mode}): total={len(records)}, "
        f"labeled={labeled}, unlabeled_pdf_pages={len(records) - labeled} -> {args.output}"
    )


if __name__ == "__main__":
    main()
