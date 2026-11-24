"""Interactive page-level detection and recognition demo."""

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path("/data/projectg4/nom-ocr-project")
RUN = ROOT / "runs/week7_recognition/full_v1"
OUTPUT = ROOT / "runs/week7_recognition/demo"

parser = argparse.ArgumentParser()
parser.add_argument(
    "--page",
    default="Luc Van Tien/nlvnpf-0059-002.jpg",
)
args = parser.parse_args()

source = RUN / "pages" / (args.page + ".jsonl")

records = [
    json.loads(line)
    for line in source.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

assert records

with Image.open(records[0]["image_path"]) as img:
    img = img.convert("RGB")
    width, height = img.size

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")

encoded = base64.b64encode(
    buffer.getvalue()
).decode("ascii")

html = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Group 4 - Week 7 OCR Demo</title>
<style>
body {
    font-family: Arial, sans-serif;
    background: #f1f5f9;
    color: #172033;
    margin: 24px;
}
.layout {
    display: flex;
    gap: 24px;
    align-items: flex-start;
    flex-wrap: wrap;
}
.page {
    position: relative;
    width: min(750px, 100%);
}
.page img {
    display: block;
    width: 100%;
}
.page svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
}
rect {
    fill: transparent;
    stroke-width: 1.5;
    cursor: pointer;
}
rect:hover, rect.selected {
    fill: #38bdf855;
    stroke: #0284c7;
    stroke-width: 3;
}
.panel {
    background: white;
    padding: 22px;
    border-radius: 10px;
    width: min(420px, 100%);
    position: sticky;
    top: 20px;
    overflow-wrap: anywhere;
}
pre {
    white-space: pre-wrap;
    background: #f1f5f9;
    padding: 12px;
}
button {
    padding: 8px 14px;
    cursor: pointer;
}
</style>
</head>

<body>

<h1>Group 4 — Hán-Nôm OCR</h1>
<p id="page-name"></p>

<p>
    <span style="color:#15803d">● Single candidate</span>
    &nbsp;
    <span style="color:#b45309">● Ambiguous</span>
    &nbsp;
    <span style="color:#dc2626">● Unmatched</span>
</p>

<button onclick="toggleLabels()">Show / hide predictions</button>

<br><br>

<div class="layout">
    <div class="page">
        <img src="data:image/png;base64,__IMAGE__">
        <svg id="overlay"
             viewBox="0 0 __WIDTH__ __HEIGHT__">
        </svg>
    </div>

    <div class="panel">
        <h2>Recognition details</h2>
        <p>Click a bounding box to inspect.</p>

        <h3 id="box"></h3>
        <p id="confidence"></p>

        <h2 id="candidates"></h2>

        <p id="ids"></p>
        <p id="winner"></p>

        <h3>L2R</h3>
        <pre id="l2r"></pre>

        <h3>R2L</h3>
        <pre id="r2l"></pre>

        <p>Predictions only. No ground-truth alignment.</p>
    </div>
</div>

<script>
const records = __RECORDS__;
const vocabulary = __VOCABULARY__;
const ns = "http://www.w3.org/2000/svg";
const overlay = document.getElementById("overlay");

document.getElementById("page-name").textContent =
    records[0].page_id + " | " + records.length + " boxes";

function describe(h) {
    return "IDS: " +
        h.tokens.map(t => vocabulary[t]).join("") +
        "\nOwn: " + h.own.toFixed(4) +
        "\nCross: " + h.cross.toFixed(4) +
        "\nScore: " + h.score.toFixed(4) +
        "\nStopped: " + h.stopped;
}

function inspect(r, rect) {
    document.querySelectorAll("rect.selected")
        .forEach(e => e.classList.remove("selected"));

    rect.classList.add("selected");

    document.getElementById("box").textContent =
        "Box " + r.box_id;

    document.getElementById("confidence").textContent =
        "YOLO confidence: " +
        (r.confidence * 100).toFixed(2) + "%";

    document.getElementById("candidates").textContent =
        r.unicode_candidates.join(" / ") || "No match";

    document.getElementById("ids").textContent =
        "IDS: " + r.chosen_ids;

    document.getElementById("winner").textContent =
        "Winner: " + r.winning_direction.toUpperCase() +
        (r.agreement ? " (agreement)" : "");

    document.getElementById("l2r").textContent =
        describe(r.l2r);

    document.getElementById("r2l").textContent =
        describe(r.r2l);
}

for (const r of records) {

    const [x1,y1,x2,y2] = r.pixel_box;

    const color =
        r.unicode_candidates.length === 0 ? "#dc2626" :
        r.unicode_candidates.length === 1 ? "#15803d" :
        "#b45309";

    const rect = document.createElementNS(ns, "rect");

    rect.setAttribute("x", x1);
    rect.setAttribute("y", y1);
    rect.setAttribute("width", x2-x1);
    rect.setAttribute("height", y2-y1);
    rect.setAttribute("stroke", color);

    rect.addEventListener("click", () => inspect(r, rect));

    overlay.appendChild(rect);

    const label = document.createElementNS(ns, "text");

    label.setAttribute("x", x1);
    label.setAttribute("y", Math.max(10, y1-2));
    label.setAttribute("font-size", "11");
    label.setAttribute("fill", color);
    label.setAttribute("pointer-events", "none");
    label.setAttribute("class", "prediction");
    label.style.display = "none";

    label.textContent =
        r.unicode_candidates.join("/") || "?";

    overlay.appendChild(label);
}

let labelsVisible = false;

function toggleLabels() {
    labelsVisible = !labelsVisible;

    document.querySelectorAll(".prediction").forEach(
        e => e.style.display = labelsVisible ? "" : "none"
    );
}
</script>

</body>
</html>
"""

from week7_ids_lookup import load_vocabulary, VOCAB_PATH

vocabulary = load_vocabulary(VOCAB_PATH)

html = (
    html.replace("__IMAGE__", encoded)
        .replace("__WIDTH__", str(width))
        .replace("__HEIGHT__", str(height))
        .replace(
            "__RECORDS__",
            json.dumps(
                records, ensure_ascii=False
            ).replace("<", "\\u003c")
        )
        .replace(
            "__VOCABULARY__",
            json.dumps(
                vocabulary, ensure_ascii=False
            ).replace("<", "\\u003c")
        )
)

OUTPUT.mkdir(parents=True, exist_ok=True)

path = OUTPUT / (Path(args.page).stem + "_demo.html")

path.write_text(html, encoding="utf-8")

print("Page:", args.page)
print("Bounding boxes:", len(records))
print("Demo:", path)
print("DEMO EXPORT: PASSED")
