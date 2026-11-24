import json
import math
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(
    "runs/week6_recognition/detector_crops/"
    "Luc Van Tien/nlvnpf-0059-002"
)

records = [
    json.loads(line)
    for line in (root / "top_tokens.jsonl")
    .read_text(encoding="utf-8").splitlines()
    if line.strip()
]

assert len(records) == 107
assert len({r["box_id"] for r in records}) == 107

records.sort(key=lambda r: r["box_id"])

# Contact sheet layout.
cols = 8
rows = math.ceil(len(records) / cols)

cell_w = 175
cell_h = 200

sheet = Image.new(
    "RGB",
    (cols * cell_w, rows * cell_h),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("DejaVuSans.ttf", 13)
except OSError:
    font = ImageFont.load_default()

font_cache = {}

def get_token_font(token):
    if token in font_cache:
        return font_cache[token]

    try:
        query = "sans:charset=" + " ".join(
            f"{ord(c):x}" for c in token
        )

        path = subprocess.check_output(
            ["fc-match", "-f", "%{file}", query],
            text=True
        ).strip()

        result = ImageFont.truetype(path, 24)

    except Exception:
        result = font

    font_cache[token] = result
    return result

for i, record in enumerate(records):

    x = (i % cols) * cell_w
    y = (i // cols) * cell_h

    with Image.open(record["crop_path"]) as source:
        image = source.convert("RGB")

    image = image.resize(
        (
            max(1, round(image.width * 115 / max(image.size))),
            max(1, round(image.height * 115 / max(image.size)))
        ),
        Image.Resampling.LANCZOS
    )

    sheet.paste(
        image,
        (
            x + (cell_w - image.width) // 2,
            y + 5 + (115 - image.height) // 2
        )
    )

    top = record["top_tokens"][0]
    confidence = record["detector_confidence"]

    conf_text = (
        f"{confidence:.3f}"
        if confidence is not None else "N/A"
    )

    draw.text(
        (x + 8, y + 125),
        f"Box {record['box_id']:04d} | YOLO {conf_text}",
        font=font,
        fill="black"
    )

    draw.text(
        (x + 8, y + 145),
        top["token"],
        font=get_token_font(top["token"]),
        fill="black"
    )

    draw.text(
        (x + 65, y + 150),
        f"ID: {top['token_id']}",
        font=font,
        fill="black"
    )

    draw.text(
        (x + 8, y + 177),
        f"Top-1 P: {top['probability']:.2%}",
        font=font,
        fill="black"
    )

    draw.rectangle(
        (x, y, x + cell_w - 1, y + cell_h - 1),
        outline="#CCCCCC"
    )

output = root / "contact_sheet_top1.png"
sheet.save(output)

print("Total crops:", len(records))
print("Contact sheet:", output.resolve())
print("CONTACT SHEET: PASSED")
