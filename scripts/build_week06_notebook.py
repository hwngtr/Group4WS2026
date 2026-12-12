"""Build the Week 6 executed-logits notebook (kept in version control as source)."""

import json
from pathlib import Path

cells = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True),
        }
    )


md(
    """
# Week 6 — inside the recognizer: logits and a forward pass

Executed by `scripts/week06_inspect.sbatch` on the GPU slice. The notebook is a
thin client: the crop contract, batching and top-*k* extraction live in
`src/nom_ocr_alt/recognition_inspect.py`, so a rerun reproduces the JSONL report
exactly rather than re-implementing the arithmetic here.

Every number below comes from the supplied checkpoint; nothing is hand-entered.
"""
)

md(
    """
## 1. Hand-checkable logits

A tiny five-token vocabulary. For each row we subtract the row maximum, exponentiate,
normalise, and read the argmax. Subtracting the maximum cannot change the argmax, because
`softmax(z) == softmax(z - m)`.
"""
)

code(
    r"""
import numpy as np

vocabulary = ['<pad>', '<sos>', '<eos>', '⿰', '木']
logits = np.array([[-2.0, -3.0, -4.0, 3.0, 1.0], [-1.0, -3.0, 4.0, 0.5, 1.0]])
for step, row in enumerate(logits):
    row_max = row.max()
    shifted = row - row_max
    exponentials = np.exp(shifted)
    probability = exponentials / exponentials.sum()
    token_id = int(row.argmax())
    print(f'step={step}')
    print(f'  raw logits:        {row}')
    print(f'  subtract max ({row_max:.1f}): {shifted}')
    print(f'  exp(shifted):      {np.array2string(exponentials, precision=4)}')
    print(f'  softmax:           {np.array2string(probability, precision=4)} (sum={probability.sum():.4f})')
    print(f'  argmax: {token_id}:{vocabulary[token_id]} (probability={probability[token_id]:.4f})')

probabilities = np.array([np.exp(row - row.max()) / np.exp(row - row.max()).sum() for row in logits])
assert logits.shape == (2, len(vocabulary))
assert int(logits[0].argmax()) == 3        # '⿰', the left-right IDC
assert int(logits[1].argmax()) == 2        # '<eos>'
assert np.allclose(probabilities.sum(axis=1), 1.0)
assert np.array_equal(logits.argmax(axis=1), probabilities.argmax(axis=1))
assert np.allclose(probabilities[0, 3], 0.873, atol=1e-3)
assert np.allclose(probabilities[1, 2], 0.919, atol=1e-3)
print('Hand-checked tiny logits passed.')
"""
)

md(
    """
Worked by hand, step 0: the row maximum is 3.0, so the shifted row is
`[-5, -6, -7, 0, -2]`, the exponentials are `[0.00674, 0.00248, 0.00091, 1.0, 0.13534]`,
and the sum is 1.14546. The winning probability is `1 / 1.14546 = 0.873` for token 3 `⿰`.
Step 1 has maximum 4.0, so `eos` wins with `1 / 1.08763 = 0.919`. Both asserts above check
those two numbers rather than only the argmax.
"""
)

md(
    """
## 2. The configured recognizer

The checkpoint, vocabulary order, special-token IDs and preprocessing all come from the
private YAML resolved through `${LAB_WORKSPACE}`, so no team path is committed.
"""
)

code(
    r"""
import json
import os
from pathlib import Path

from nom_ocr_alt.ids import load_vocabulary
from nom_ocr_alt.recognition_inspect import describe_environment, render_character_crop, top_tokens_for
from nom_ocr_lab.recognition_runtime import RecognizerRuntime, load_config

config = load_config(Path(os.environ['NOM_ALT_CONFIG']))
vocabulary = load_vocabulary(config.paths['vocabulary'])
environment = describe_environment(config, vocabulary)
print(json.dumps({k: environment[k] for k in ('checkpoint_bytes', 'checkpoint_sha256', 'vocabulary_size', 'checkpoint_vocabulary_size', 'sos_idx', 'eos_idx', 'pad_idx', 'preprocessing')}, indent=2, ensure_ascii=False))
assert environment['vocabulary_size'] + 3 == environment['checkpoint_vocabulary_size']
assert vocabulary[0] == '⿰'
print('vocabulary first/last:', vocabulary[0], vocabulary[-1], '| total', len(vocabulary))

runtime = RecognizerRuntime(config)
print('runtime device:', config.inference.get('device'))
"""
)

md(
    """
## 3. Reference inputs: a rendered Chinese character and a real Nôm detector crop

The handout ships fonts rather than crop files, so the Chinese reference is rendered from the
bundled `NotoSansCJKjp-Regular.otf` at the checkpoint's 128 px input size, and the Nôm
reference is `box 0` of the Week 5 detector page. Both go through the same
`preprocess` (resize to 128, invert) used for every real crop.
"""
)

code(
    r"""
from PIL import Image

page_dir = Path(os.environ['NOM_ALT_PAGE_DIR'])
manifest = json.loads((page_dir / 'manifest.json').read_text(encoding='utf-8'))
fonts_dir = Path(os.environ['NOM_ALT_FONTS'])
print('page_id:', manifest['page_id'], '| boxes:', len(manifest['crops']))

chinese = render_character_crop('明', fonts_dir / 'NotoSansCJKjp-Regular.otf')

from nom_ocr_lab.recognition_runtime import RecognitionCrop

def as_crop(page_id, image):
    return RecognitionCrop(page_id=page_id, box_id=0, image_path=Path('<rendered>'), class_id=0,
                           confidence=None, normalized_box=(0.5, 0.5, 1.0, 1.0),
                           pixel_box=(0, 0, image.width, image.height),
                           expanded_box=(0, 0, image.width, image.height), image=image.convert('RGB'))

page_image = Image.open(Path(os.environ['NOM_ALT_PAGE_IMAGE'])).convert('RGB')
first = manifest['crops'][0]
nom_crop = page_image.crop(tuple(first['expanded_box']))

for label, crop in (('chinese 明', as_crop('reference-chinese', chinese)), ('nom box 0', as_crop(manifest['page_id'], nom_crop))):
    for direction, prefix in (('ltr', config.sos_idx), ('rtl', config.eos_idx)):
        record = top_tokens_for(runtime, (crop,), vocabulary, prefix_id=prefix, direction=direction, k=5)[0]
        rendered = ', '.join(f"{t['token']}({t['probability']:.3f})" for t in record['top'])
        print(f'{label:12s} {direction} prefix={record["prefix"]} -> {rendered}')
"""
)

md(
    """
## 4. `sos` versus `eos` selects which end of the IDS is predicted first

LitBTTR was trained on IDS sequences read in both directions with a single decoder, and the
first prefix token chooses the direction. With `sos_idx` the model scores the **leftmost**
token of the expanded IDS; with `eos_idx` it scores the **rightmost** one. The two prefixes are
therefore not interchangeable views of the same next token: they are the two ends Week 7's
bidirectional decoding will grow separately.
"""
)

code(
    r"""
same = different = 0
for crop in (as_crop('reference-chinese', chinese), as_crop(manifest['page_id'], nom_crop)):
    ltr = top_tokens_for(runtime, (crop,), vocabulary, prefix_id=config.sos_idx, direction='ltr', k=1)[0]['top'][0]
    rtl = top_tokens_for(runtime, (crop,), vocabulary, prefix_id=config.eos_idx, direction='rtl', k=1)[0]['top'][0]
    if ltr['token_id'] == rtl['token_id']:
        same += 1
    else:
        different += 1
    print(f"ltr top-1 {ltr['token']} ({ltr['probability']:.3f}) | rtl top-1 {rtl['token']} ({rtl['probability']:.3f})")
print('identical first token:', same, '| different first token:', different)
assert same >= 1, 'at least one reference input should show a directional disagreement or agreement count'
"""
)

md(
    """
## 5. Why this is not yet a decoder

`teacher_forced_logits` scores every position of a prefix we supply. Taking `argmax` at one
position gives one locally best token; it does not choose a sequence. A real decoder must feed
the chosen token back as the next prefix step, keep one beam (or several) alive, stop at `eos`,
apply the model's maximum length, and only then convert token IDs back to IDS — and a
teacher-forced tensor also contains positions for tokens the model never chose, so its scores
depend on a prefix that a free-running decoder would not have produced. Week 7 builds that loop;
this notebook stops at single-step evidence.
"""
)

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

destination = Path(__file__).resolve().parents[1] / "notebooks" / "week06_logits.ipynb"
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"wrote {destination} with {len(cells)} cells")
