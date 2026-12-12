"""Week 2: Full NomNaOCR readiness audit and OCR edit-distance simulation (no image exports)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import median

# Allow importing sibling src/ package cleanly without editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nom_ocr_alt.distances import (
    character_error_rate,
    hamming_distance,
    lcs_distance,
    lcs_similarity,
    levenshtein_distance,
    normalized_edit_similarity,
    osa_damerau_levenshtein_distance,
)
from nom_ocr_lab import discover_page_pairs, read_detection_annotations, read_line_annotations
from nom_ocr_lab.annotations import parse_detection_annotation, parse_line_annotation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Week 2 NomNaOCR EDA audit and edit-distance check.")
    parser.add_argument(
        "--full-root",
        type=Path,
        default=Path(os.environ.get("NOMNAOCR_ROOT", "/data/shared/project2026/nomnaocr")),
    )
    parser.add_argument("--sample-root", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser.parse_args()


def files_below(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else []


def main() -> int:
    args = parse_args()
    sample_root = args.sample_root
    if sample_root is None:
        lab_ws = os.environ.get("LAB_WORKSPACE")
        if not lab_ws:
            raise RuntimeError("Pass --sample-root or set LAB_WORKSPACE.")
        sample_root = Path(lab_ws) / "datasets" / "nomnaocr-sample"

    full_root = args.full_root
    inventory_summary: dict[str, dict] = {}
    inventory_paths: dict[str, list[Path]] = {}
    for name in ("images", "line_labels", "detection_labels"):
        paths = files_below(full_root / name)
        inventory_paths[name] = paths
        suffixes = Counter(p.suffix.lower() or "<none>" for p in paths)
        total_bytes = sum(p.stat().st_size for p in paths)
        inventory_summary[name] = {
            "files": len(paths),
            "bytes": total_bytes,
            "formats": dict(suffixes),
        }

    image_keys = {p.relative_to(full_root / "images").with_suffix("") for p in inventory_paths["images"]}
    line_keys = {p.relative_to(full_root / "line_labels").with_suffix("") for p in inventory_paths["line_labels"]}
    det_keys = {
        p.relative_to(full_root / "detection_labels").with_suffix("")
        for p in inventory_paths["detection_labels"]
    }
    full_pairs = discover_page_pairs(full_root)

    line_rows = malformed_line_rows = question_mark_rows = question_mark_chars = transcribed_chars = 0
    malformed_line_examples: list[list] = []
    for label_path in inventory_paths["line_labels"]:
        for lineno, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            line_rows += 1
            try:
                ann = parse_line_annotation(raw)
            except ValueError as err:
                malformed_line_rows += 1
                if len(malformed_line_examples) < 5:
                    malformed_line_examples.append([str(label_path), lineno, str(err)])
                continue
            if "?" in ann.text:
                question_mark_rows += 1
                question_mark_chars += ann.text.count("?")
            transcribed_chars += len(ann.text)

    det_rows = malformed_det_rows = 0
    malformed_det_examples: list[list] = []
    for label_path in inventory_paths["detection_labels"]:
        for lineno, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            det_rows += 1
            try:
                parse_detection_annotation(raw)
            except ValueError as err:
                malformed_det_rows += 1
                if len(malformed_det_examples) < 5:
                    malformed_det_examples.append([str(label_path), lineno, str(err)])

    count_gaps: list[int] = []
    exact_count_pages = 0
    pages_with_malformed_det = 0
    doc_stats: dict[str, dict[str, int]] = {}
    for pair in full_pairs:
        doc = pair.relative_image.parts[0]
        lines = read_line_annotations(pair.label_path)
        n_chars = sum(len(x.text) for x in lines)
        raw_det_lines = [
            raw for raw in pair.detection_label_path.read_text(encoding="utf-8").splitlines() if raw.strip()
        ]
        n_boxes = len(raw_det_lines)
        page_bad_det = 0
        for raw in raw_det_lines:
            try:
                parse_detection_annotation(raw)
            except ValueError:
                page_bad_det += 1
        if page_bad_det:
            pages_with_malformed_det += 1

        count_gaps.append(n_boxes - n_chars)
        exact_count_pages += int(n_boxes == n_chars)

        entry = doc_stats.setdefault(
            doc, {"pages": 0, "lines": 0, "chars": 0, "boxes": 0, "exact_pages": 0, "malformed_det_rows": 0}
        )
        entry["pages"] += 1
        entry["lines"] += len(lines)
        entry["chars"] += n_chars
        entry["boxes"] += n_boxes
        entry["exact_pages"] += int(n_boxes == n_chars)
        entry["malformed_det_rows"] += page_bad_det

    # Controlled OCR-error simulation on the longest line in the Week 1 5-page sample.
    sample_pairs = discover_page_pairs(sample_root)
    sample_lines = [ann.text for pair in sample_pairs for ann in read_line_annotations(pair.label_path)]
    reference = unicodedata.normalize("NFC", max(sample_lines, key=len))
    mid = len(reference) // 2
    replacement = "□" if reference[mid] != "□" else "?"
    hypotheses = {
        "exact copy": reference,
        "substitution (recognizer confusion)": reference[:mid] + replacement + reference[mid + 1 :],
        "deletion (missed character/box)": reference[:mid] + reference[mid + 1 :],
        "insertion (duplicate/extra character)": reference[:mid] + reference[mid] + reference[mid:],
        "transposition (ordering error)": reference[:mid] + reference[mid + 1] + reference[mid] + reference[mid + 2 :],
    }

    sim_rows = []
    for scenario, hyp in hypotheses.items():
        ham = hamming_distance(reference, hyp) if len(reference) == len(hyp) else None
        lev = levenshtein_distance(reference, hyp)
        osa = osa_damerau_levenshtein_distance(reference, hyp)
        sim_rows.append(
            {
                "scenario": scenario,
                "hamming": ham,
                "levenshtein": lev,
                "cer": round(character_error_rate(reference, hyp), 4),
                "norm_lev_sim": round(normalized_edit_similarity(reference, hyp), 4),
                "osa": osa,
                "lcs_dist": lcs_distance(reference, hyp),
                "lcs_sim": round(lcs_similarity(reference, hyp), 4),
            }
        )

    report = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "full_root": str(full_root),
        "sample_root": str(sample_root),
        "inventory": inventory_summary,
        "pairing": {
            "complete_triplets": len(full_pairs),
            "images_missing_line_labels": len(image_keys - line_keys),
            "images_missing_detection_labels": len(image_keys - det_keys),
            "orphan_label_files": len((line_keys | det_keys) - image_keys),
        },
        "line_labels": {
            "valid_rows": line_rows - malformed_line_rows,
            "malformed_rows": malformed_line_rows,
            "transcribed_code_points": transcribed_chars,
            "rows_with_question_mark": question_mark_rows,
            "question_mark_count": question_mark_chars,
            "malformed_examples": malformed_line_examples,
        },
        "detection_labels_reference": {
            "valid_rows": det_rows - malformed_det_rows,
            "malformed_rows": malformed_det_rows,
            "pages_with_malformed_rows": pages_with_malformed_det,
            "malformed_examples": malformed_det_examples,
        },
        "box_vs_char_counts": {
            "exact_count_pages": exact_count_pages,
            "total_pages": len(full_pairs),
            "exact_count_pct": round(100.0 * exact_count_pages / max(len(full_pairs), 1), 2),
            "median_diff": median(count_gaps),
            "min_diff": min(count_gaps),
            "max_diff": max(count_gaps),
        },
        "documents": dict(sorted(doc_stats.items())),
        "ocr_simulation": {
            "reference": reference,
            "reference_len": len(reference),
            "pivot_index": mid,
            "rows": sim_rows,
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"SLURM_JOB_ID={report['slurm_job_id']} | triplets={len(full_pairs)} | docs={len(doc_stats)}")
    print(
        f"Lines: valid={report['line_labels']['valid_rows']} malformed={malformed_line_rows} "
        f"chars={transcribed_chars} '?'_rows={question_mark_rows} ('?'_chars={question_mark_chars})"
    )
    print(f"Det boxes (pretrained ref): valid={report['detection_labels_reference']['valid_rows']} malformed={malformed_det_rows}")
    print(
        f"Equal box/char pages: {exact_count_pages}/{len(full_pairs)} "
        f"({report['box_vs_char_counts']['exact_count_pct']}%) | "
        f"diff median={median(count_gaps):.1f}, min={min(count_gaps)}, max={max(count_gaps)}"
    )
    print(f"\nReference ({len(reference)} chars): {reference}")
    print(f"{'Scenario':38} {'Ham':>4} {'Lev':>4} {'CER':>7} {'NormLev':>8} {'OSA':>4} {'LCSsim':>7}")
    for r in sim_rows:
        ham_s = str(r["hamming"]) if r["hamming"] is not None else "n/a"
        print(
            f"{r['scenario']:38} {ham_s:>4} {r['levenshtein']:4d} {r['cer']:7.4f} "
            f"{r['norm_lev_sim']:8.4f} {r['osa']:4d} {r['lcs_sim']:7.4f}"
        )
    print(f"\nWrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
