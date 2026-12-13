"""Anti-leakage Group Split over Corpus A ensuring zero group, doc, or image overlap."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.data.vietfintab_parser import canonicalize_ticker

SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")
DEFAULT_RATIOS: dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}


def compute_group_id(record: dict[str, Any]) -> str:
    """Primary split group key: canonical `company_ticker` when known else `doc_id`."""
    ticker = canonicalize_ticker(record.get("company_ticker"))
    if ticker:
        return f"ticker:{ticker}"
    doc_id = str(record.get("doc_id") or record.get("record_id") or "").strip()
    if not doc_id:
        raise ValueError(f"Record missing both company_ticker and doc_id: {record}")
    return f"doc:{doc_id}"


def deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate exact `image_sha256` (preferring labeled records over unlabeled ones)."""
    best_by_hash: dict[str, dict[str, Any]] = {}
    no_hash: list[dict[str, Any]] = []
    for rec in records:
        sha = str(rec.get("image_sha256") or "").strip()
        if not sha:
            no_hash.append(rec)
            continue
        existing = best_by_hash.get(sha)
        if existing is None or (
            existing.get("gt_extraction") is None and rec.get("gt_extraction") is not None
        ):
            best_by_hash[sha] = rec
    return list(best_by_hash.values()) + no_hash


def verify_no_leakage(manifests: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Verify ZERO overlap across splits on `group_id`, `doc_id`, and `image_sha256`."""
    split_groups: dict[str, set[str]] = {}
    split_docs: dict[str, set[str]] = {}
    split_hashes: dict[str, set[str]] = {}

    for split_name, manifest in manifests.items():
        recs = manifest.get("records", [])
        split_groups[split_name] = {compute_group_id(r) for r in recs}
        split_docs[split_name] = {str(r["doc_id"]) for r in recs if r.get("doc_id")}
        split_hashes[split_name] = {
            str(r["image_sha256"]) for r in recs if r.get("image_sha256")
        }

    group_overlap = 0
    doc_overlap = 0
    hash_overlap = 0
    names = list(manifests.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            group_overlap += len(split_groups[a] & split_groups[b])
            doc_overlap += len(split_docs[a] & split_docs[b])
            hash_overlap += len(split_hashes[a] & split_hashes[b])

    total_leakage = group_overlap + doc_overlap + hash_overlap
    return {
        "group_overlap": group_overlap,
        "doc_overlap": doc_overlap,
        "image_hash_overlap": hash_overlap,
        "leakage_count": total_leakage,
    }


def _assign_groups(
    groups: list[tuple[str, list[dict[str, Any]]]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministic greedy bin-packing of groups into train/val/test."""
    rng = random.Random(seed)

    # Separate labeled-bearing groups from PDF-only groups so every split gets labeled samples
    labeled_groups = [g for g in groups if any(r.get("gt_extraction") is not None for r in g[1])]
    unlabeled_groups = [g for g in groups if all(r.get("gt_extraction") is None for r in g[1])]

    rng.shuffle(labeled_groups)
    rng.shuffle(unlabeled_groups)
    # Largest groups packed greedily after seeded tie-break
    labeled_groups.sort(key=lambda g: len(g[1]), reverse=True)
    unlabeled_groups.sort(key=lambda g: len(g[1]), reverse=True)

    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLIT_NAMES}
    labeled_counts: dict[str, int] = {s: 0 for s in SPLIT_NAMES}
    total_counts: dict[str, int] = {s: 0 for s in SPLIT_NAMES}

    # Ensure test and val each receive at least 1 labeled group when >= 3 labeled groups exist
    if len(labeled_groups) >= 3:
        # Pick smaller/medium groups first for val and test so train keeps majority
        ordered = sorted(labeled_groups, key=lambda g: len(g[1]))
        val_seed_g = ordered[0]
        test_seed_g = ordered[1]
        remaining_labeled = [
            g for g in labeled_groups if g[0] not in {val_seed_g[0], test_seed_g[0]}
        ]
        for target_split, grp in (("val", val_seed_g), ("test", test_seed_g)):
            _, recs = grp
            buckets[target_split].extend(recs)
            total_counts[target_split] += len(recs)
            labeled_counts[target_split] += sum(
                1 for r in recs if r.get("gt_extraction") is not None
            )
    else:
        remaining_labeled = labeled_groups

    def pick_split(counts: dict[str, int]) -> str:
        total = max(1, sum(counts.values()))
        # Pick split most below its target ratio
        return max(
            SPLIT_NAMES,
            key=lambda s: (ratios[s] - (counts[s] / float(total)), ratios[s]),
        )

    for _, recs in remaining_labeled:
        target = pick_split(labeled_counts)
        buckets[target].extend(recs)
        total_counts[target] += len(recs)
        labeled_counts[target] += sum(1 for r in recs if r.get("gt_extraction") is not None)

    for _, recs in unlabeled_groups:
        target = pick_split(total_counts)
        buckets[target].extend(recs)
        total_counts[target] += len(recs)

    return buckets


def run_group_split(
    *,
    input_path: Path,
    output_dir: Path,
    mode: str,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Read Corpus A JSONL, deduplicate images, perform group split, and write manifests."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Corpus A records file not found at {input_path}. "
            "Run `python -m src.data.prepare_corpus_a` first."
        )
    raw_records = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    deduped = deduplicate_records(raw_records)

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in deduped:
        by_group[compute_group_id(rec)].append(rec)

    grouped_list = sorted(by_group.items(), key=lambda kv: kv[0])
    buckets = _assign_groups(grouped_list, DEFAULT_RATIOS, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, dict[str, Any]] = {}
    for split_name in SPLIT_NAMES:
        recs = sorted(buckets[split_name], key=lambda r: str(r["record_id"]))
        groups_in_split = sorted({compute_group_id(r) for r in recs})
        labeled_in_split = sum(1 for r in recs if r.get("gt_extraction") is not None)
        body_bytes = json.dumps(recs, sort_keys=True, ensure_ascii=False).encode("utf-8")
        manifest_obj: dict[str, Any] = {
            "split": split_name,
            "mode": mode,
            "seed": seed,
            "group_count": len(groups_in_split),
            "record_count": len(recs),
            "labeled_count": labeled_in_split,
            "groups": groups_in_split,
            "manifest_sha256": hashlib.sha256(body_bytes).hexdigest(),
            "records": recs,
        }
        out_file = output_dir / f"{split_name}_manifest.json"
        out_file.write_text(
            json.dumps(manifest_obj, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        manifests[split_name] = manifest_obj

    return manifests


def main() -> None:
    parser = argparse.ArgumentParser(description="Anti-leakage group split for Corpus A.")
    parser.add_argument("--input", type=Path, default=Path("data/interim/corpus_a_records.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/splits"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-no-leakage", action="store_true")
    args = parser.parse_args()

    manifests = run_group_split(
        input_path=args.input,
        output_dir=args.output_dir,
        mode=args.mode,
        seed=args.seed,
    )
    leak_report = verify_no_leakage(manifests)

    for s in SPLIT_NAMES:
        m = manifests[s]
        print(
            f"Split {s:5s}: groups={m['group_count']:3d}, records={m['record_count']:4d}, "
            f"labeled={m['labeled_count']:4d}, sha256={m['manifest_sha256'][:12]}"
        )
    print(f"Leakage check: {leak_report}")
    if args.verify_no_leakage and leak_report["leakage_count"] != 0:
        raise SystemExit(f"CRITICAL: Leakage detected across splits: {leak_report}")


if __name__ == "__main__":
    main()
