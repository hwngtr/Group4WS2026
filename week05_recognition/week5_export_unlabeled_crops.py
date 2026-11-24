import csv
import json
from pathlib import Path
from collections import Counter
from urllib.parse import quote

from nom_ocr_lab.annotations import read_line_annotations
from nom_ocr_lab.recognition import (
    load_expanded_ids,
    load_vocabulary,
    reverse_ids,
    text_to_ids,
)

COURSE_ROOT = Path("/data/projectg4/project-ws2026")
CORPUS_ROOT = Path("/data/shared/project2026/nomnaocr")

IDS_FILE = COURSE_ROOT / "nom-ids/ids_exp.txt"
VOCAB_FILE = COURSE_ROOT / "nom-ids/vocab_ids.txt"

IMAGE_ROOT = CORPUS_ROOT / "images"
LABEL_ROOT = CORPUS_ROOT / "line_labels"

OUTPUT = Path("runs/week5_expanded_ids")
OUTPUT.mkdir(parents=True, exist_ok=True)

# 1. Load official resources

expanded = load_expanded_ids(IDS_FILE)
vocabulary = load_vocabulary(VOCAB_FILE)
reverse = reverse_ids(expanded)

print("===== OFFICIAL RESOURCES =====")
print("Dictionary size:", len(expanded))
print("Vocabulary size:", len(vocabulary))

# 2. Validate the official converter

expected = {
    "休": "⿰亻木",
    "好": "⿰女子",
    "字": "⿱宀子",
    "明": "⿰日月",
    "林": "⿰木木",
}

reference = text_to_ids("休好字明林", expanded)
observed = {r.character: r.ids for r in reference}

assert observed == expected, (observed, expected)

print("\n===== REFERENCE TEST =====")

for record in reference:
    print(
        record.character,
        record.ids,
        list(record.tokens),
    )

print("Five Chinese reference conversions passed.")

# 3. Locate every corpus page

suffixes = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

images = sorted(
    p for p in IMAGE_ROOT.rglob("*")
    if p.is_file() and p.suffix.lower() in suffixes
)

if not images:
    raise RuntimeError("No page images found")

print("\n===== CORPUS AUDIT =====")
print("Available pages:", len(images))

for image_path in images:
    relative = image_path.relative_to(IMAGE_ROOT)
    label_path = LABEL_ROOT / relative.with_suffix(".txt")
    if not label_path.is_file():
        raise FileNotFoundError(label_path)

total = 0
covered = 0
line_count = 0

all_characters = set()
covered_characters = set()
missing = Counter()
examples = {}

# 4. Convert every line and record OOV locations

with (
    (OUTPUT / "character_ids.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as all_file,
    (OUTPUT / "oov_locations.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as oov_file,
):
    all_writer = csv.writer(all_file, delimiter="\t")
    oov_writer = csv.writer(oov_file, delimiter="\t")

    header = [
        "image_path",
        "label_path",
        "line_number",
        "record_index",
        "character",
        "codepoint",
        "expanded_ids",
        "tokens",
        "status",
        "zi_tools_url",
    ]

    all_writer.writerow(header)
    oov_writer.writerow(header)

    for page_index, image_path in enumerate(images, 1):
        relative = image_path.relative_to(IMAGE_ROOT)
        label_path = LABEL_ROOT / relative.with_suffix(".txt")

        annotations = read_line_annotations(label_path)

        for line_number, annotation in enumerate(annotations, 1):
            line_count += 1

            records = text_to_ids(annotation.text, expanded)

            for index, record in enumerate(records, 1):
                char = record.character
                total += 1
                all_characters.add(char)

                row = [
                    str(image_path),
                    str(label_path),
                    line_number,
                    index,
                    char,
                    f"U+{ord(char):04X}",
                    record.ids or "",
                    " ".join(record.tokens or []),
                    record.status,
                    f"https://zi.tools/zi/{quote(char)}",
                ]

                all_writer.writerow(row)

                if record.status == "covered":
                    covered += 1
                    covered_characters.add(char)

                elif record.status == "oov":
                    missing[char] += 1
                    oov_writer.writerow(row)

                    examples.setdefault(
                        char,
                        (str(image_path), str(label_path)),
                    )

        if page_index % 250 == 0:
            print(f"Processed {page_index}/{len(images)} pages")

# 5. Summarize missing characters

with (OUTPUT / "missing_characters.tsv").open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.writer(f, delimiter="\t")

    writer.writerow([
        "character",
        "codepoint",
        "count",
        "example_image",
        "example_label",
    ])

    for char, count in missing.most_common():
        writer.writerow([
            char,
            f"U+{ord(char):04X}",
            count,
            *examples[char],
        ])

# 6. Coverage report

report = {
    "dictionary": str(IDS_FILE),
    "dictionary_size": len(expanded),
    "vocabulary_size": len(vocabulary),
    "reference_test": "PASSED",
    "pages": len(images),
    "lines": line_count,
    "total_characters": total,
    "covered_characters": covered,
    "missing_occurrences": sum(missing.values()),
    "unique_characters": len(all_characters),
    "unique_covered": len(covered_characters),
    "unique_missing": len(missing),
    "occurrence_coverage_percent": round(
        covered / total * 100, 4
    ) if total else 0,
    "unique_coverage_percent": round(
        len(covered_characters) / len(all_characters) * 100, 4
    ) if all_characters else 0,
}

(OUTPUT / "coverage.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n===== FINAL COVERAGE REPORT =====")
print(json.dumps(report, ensure_ascii=False, indent=2))

print("\n===== TOP 10 OOV CHARACTERS =====")

for char, count in missing.most_common(10):
    print(char, f"U+{ord(char):04X}", count)

print("\nOutput directory:", OUTPUT)
