from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

font_path = (
    Path.home()
    / ".local/share/fonts/NomNaTong/NomNaTong-Regular.ttf"
)

if not font_path.exists():
    raise FileNotFoundError(f"Font not found: {font_path}")

# Codepoint, number of occurrences, example text context
items = [
    (0xF047C, 562, "𡛔辰節行{}句捞𨉓"),
    (0xF070B, 505, "𦊚方渚特桑蓬{}勾"),
    (0xF061A, 224, "戈䀡{}倍踈兮㐌仃"),
    (0xF02C7, 171, "{}唎柴呐前程󰝸差"),
    (0xF0C51, 145, "如是乎觀史所載太宗真情之感{}於骨肉相"),
    (0xF0832, 144, "丿{}﨤伴故知"),
    (0xF006E, 142, "一遵前史書式皆所以尊正統而黜僭偽{}大"),
    (0xF0C47, 137, "名臣之{}置進士之科侍經筵之有其官"),
    (0xF000B, 110, "於史{}之中試嘗考之"),
    (0xF0482, 107, "行廢丁皇之子而降為衛王則無君臣之{}生"),
]

title_font = ImageFont.truetype(str(font_path), 30)
glyph_font = ImageFont.truetype(str(font_path), 58)
context_font = ImageFont.truetype(str(font_path), 30)
label_font = ImageFont.truetype(str(font_path), 22)

row_height = 105
image = Image.new(
    "RGB",
    (1800, 70 + row_height * len(items)),
    "white"
)
draw = ImageDraw.Draw(image)

draw.text(
    (25, 15),
    "NomNaTong PUA Glyph Inspection",
    font=title_font,
    fill="black"
)

for index, (cp, count, template) in enumerate(items):
    y = 70 + index * row_height
    char = chr(cp)
    context = template.format(char)

    draw.line(
        (20, y + row_height - 5, 1780, y + row_height - 5),
        fill="#DDDDDD",
        width=1
    )

    draw.text(
        (25, y + 5),
        f"U+{cp:05X}",
        font=label_font,
        fill="black"
    )
    draw.text(
        (25, y + 40),
        f"Count: {count}",
        font=label_font,
        fill="#555555"
    )

    # Render the PUA glyph using NomNaTong.
    draw.text(
        (300, y + 8),
        char,
        font=glyph_font,
        fill="black"
    )

    draw.text(
        (440, y + 28),
        context,
        font=context_font,
        fill="black"
    )

output = Path("runs/week5_pua_font_check.png")
output.parent.mkdir(parents=True, exist_ok=True)
image.save(output)

print(f"Saved: {output.resolve()}")
print(f"Font used: {font_path}")
print(f"Glyphs rendered: {len(items)}")
