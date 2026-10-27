import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / "runs/week5_reviewed_sample_crops/manifest.tsv"
IDS_FILE = ROOT / "resources/ids/ids_merged.tsv"
OUT_FILE = ROOT / "runs/week5_reviewed_sample_crops/manifest_with_ids.tsv"
REPORT_FILE = ROOT / "runs/week5_reviewed_sample_crops/ids_attachment_report.json"


def load_ids(path):
    mapping = {}

    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)

        for row in reader:
            if len(row) < 3 or not row[1]:
                continue

            character = row[1]
            primary = row[2]
            alternatives = [x for x in row[3:] if x]

            mapping[character] = {
                "primary_ids": primary,
                "alternative_ids": ";".join(alternatives),
            }

    return mapping


def main():
    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)
    if not IDS_FILE.exists():
        raise FileNotFoundError(IDS_FILE)

    ids_map = load_ids(IDS_FILE)

    counts = {
        "total_crops": 0,
        "ids_found": 0,
        "ids_missing": 0,
        "missing_characters": {},
    }

    with (
        MANIFEST.open(encoding="utf-8", newline="") as source,
        OUT_FILE.open("w", encoding="utf-8", newline="") as destination,
    ):
        reader = csv.DictReader(source, delimiter="\t")

        extra_fields = [
            "primary_ids",
            "alternative_ids",
            "ids_found",
            "review_status",
        ]

        fieldnames = list(reader.fieldnames or []) + extra_fields
        writer = csv.DictWriter(
            destination,
            fieldnames=fieldnames,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()

        for row in reader:
            character = row["character"]
            record = ids_map.get(character)

            row["primary_ids"] = record["primary_ids"] if record else ""
            row["alternative_ids"] = (
                record["alternative_ids"] if record else ""
            )
            row["ids_found"] = int(record is not None)

            # The mapping and visual review are preliminary.
            row["review_status"] = "PRELIMINARY_REVIEW"

            counts["total_crops"] += 1

            if record:
                counts["ids_found"] += 1
            else:
                counts["ids_missing"] += 1
                counts["missing_characters"][character] = (
                    counts["missing_characters"].get(character, 0) + 1
                )

            writer.writerow(row)

    report = {
        **counts,
        "ids_dictionary": str(IDS_FILE.relative_to(ROOT)),
        "manifest": str(OUT_FILE.relative_to(ROOT)),
        "note": (
            "IDS lookup success does not prove the crop-character alignment "
            "or IDS correctness. The 37 crops remain preliminary samples."
        ),
    }

    REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
