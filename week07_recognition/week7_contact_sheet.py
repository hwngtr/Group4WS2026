"""Visual inspection of Week 7 recognition results."""

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from fontTools.ttLib import TTFont

ROOT = Path("/data/projectg4/nom-ocr-project")

OUTPUT = (
    ROOT / "runs/week7_recognition/pages"
    / "Luc Van Tien/nlvnpf-0059-002"
)

ASSETS = Path("/data/projectg4/models/nom-ids/assets")

records = [
    json.loads(line)
    for line in (OUTPUT / "recognition.jsonl")
    .read_text(encoding="utf-8").splitlines()
    if line.strip()
]

assert len(records) == 107
assert len({r["box_id"] for r in records}) == 107

fonts = []

for name in [
    "HanaMinA.ttf",
    "HanaMinB.ttf",
    "NomNaTong-Regular.ttf",
]:
    path = ASSETS / name

    if path.exists():
        with TTFont(path) as font:
            cmap = set(font.getBestCmap())

        fonts.append((
            ImageFont.truetype(str(path), 18),
            cmap,
        ))

default = ImageFont.truetype("DejaVuSans.ttf", 14)

assert fonts, "Han-Nom fonts not found"


def draw_unicode(draw, xy, text, width, color="black"):
    x, y = xy
    origin = x

    for char in text:

        font = next(
            (f for f, cmap in fonts if ord(char) in cmap),
            default,
        )

        advance = draw.textlength(char, font=font)

        if x + advance > origin + width - 12:
            draw.text((x, y), "...", font=default, fill=color)
            break

        draw.text(
            (x, y), char,
            font=font, fill=color,
        )

        x += advance


def make_sheet(items, filename):

    cols = 6
    cell_w = 230
    cell_h = 215

    rows = math.ceil(len(items) / cols)

    sheet = Image.new(
        "RGB",
        (cols * cell_w, rows * cell_h),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    for i, record in enumerate(items):

        x = (i % cols) * cell_w
        y = (i // cols) * cell_h

        candidates = record["unicode_candidates"]

        color = (
            "#15803d" if len(candidates) == 1
            else "#b45309" if candidates
            else "#dc2626"
        )

        draw.rectangle(
            (x + 2, y + 2,
             x + cell_w - 3, y + cell_h - 3),
            outline=color,
            width=2,
        )

        draw.text(
            (x + 10, y + 8),
            f"Box {record['box_id']:03d}",
            font=default,
            fill="black",
        )

        path = Path(record["crop_path"])

        if not path.is_absolute():
            path = ROOT / path

        with Image.open(path) as image:
            crop = ImageOps.contain(
                image.convert("RGB"), (110, 110)
            )

        sheet.paste(
            crop,
            (x + (cell_w - crop.width) // 2, y + 30),
        )

        direction = (
            "AGREE" if record["agreement"]
            else record["winning_direction"].upper()
        )

        draw.text(
            (x + 10, y + 143),
            f"YOLO: {record['confidence']:.3f} | {direction}",
            font=default,
            fill="black",
        )

        draw_unicode(
            draw,
            (x + 10, y + 164),
            "IDS: " + record["chosen_ids"],
            cell_w - 20,
        )

        draw_unicode(
            draw,
            (x + 10, y + 188),
            " ".join(candidates) if candidates else "No match",
            cell_w - 20,
            color,
        )

    path = OUTPUT / filename
    sheet.save(path)

    print("Saved:", path)


make_sheet(records, "contact_sheet_recognition.png")

make_sheet(
    [r for r in records if len(r["unicode_candidates"]) > 1],
    "contact_sheet_ambiguous.png",
)

make_sheet(
    [r for r in records if not r["unicode_candidates"]],
    "contact_sheet_unmatched.png",
)

print("CONTACT SHEETS: PASSED")
