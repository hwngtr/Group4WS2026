---
theme: default
title: Confidence-Weighted Nôm OCR
info: |
  Group 4 midterm presentation, Week 8, VGU WS 2026.
  Detection and recognition results, error analysis, alignment plan.
class: cover
colorSchema: dark
transition: slide-left
highlighter: shiki
lineNumbers: false
mdc: true
layout: cover
---

<div class="hero">

<div class="eyebrow">// VGU · WS 2026 · Hán-Nôm OCR · Group 4</div>

# Confidence-Weighted<br>Nôm OCR

<div class="hero-sub">Detect every character, describe it as IDS, align it with the line transcription, then retrain on what the alignment can prove.</div>

<div class="hero-meta">
  <span>Midterm · Week 8</span>
  <span class="sep"></span>
  <span>Wed 16 Dec 2026</span>
  <span class="sep"></span>
  <span>15 min + Q&amp;A</span>
</div>

</div>

<!--
0:00-0:20. One sentence: we rebuilt the whole pipeline from scratch, and today we show what is measured, what is not, and how we get from boxes to labels.
-->


---
layout: default
class: team

---

<div class="eyebrow">// Required slide · each member presents their own row</div>

# Team and contributions

<div class="team-note">Replace the placeholder rows with the real roster. Keep one row per member, and let each member describe their own entry in one sentence.</div>

| Member | Role | Contribution, Weeks 1–7 |
| --- | --- | --- |
| [Member 1] | [role] | TODO: one concise sentence, e.g. "Weeks 1–2: workspace, EDA, edit-distance metrics" |
| [Member 2] | [role] | TODO: contribution |
| [Member 3] | [role] | TODO: contribution |
| [Member 4] | [role] | TODO: contribution |
| [Member 5] | [role] | TODO: contribution |

<!--
0:20-1:35. About 15 s per member. The rubric is the row itself: role plus a concise contribution for Weeks 1-7. Do not read the table. Let each person say their own line.
-->


---
layout: default
class: problem

---

<div class="eyebrow">// The problem</div>

# A page is hundreds of boxes with no identity

<div class="metric-row">
  <div class="metric"><div class="value">2,953</div><div class="label">pages in the corpus</div></div>
  <div class="metric"><div class="value">467,276</div><div class="label">detected boxes</div></div>
  <div class="metric accent"><div class="value">0</div><div class="label">per-box character labels</div></div>
</div>

<div class="cols">
<div>

### Why it is hard

- The character inventory is huge and uneven: rare variants appear a handful of times.
- A line label carries a **polygon** and a **line transcription**, not "this box is this character".
- Missed, split or merged detections make positional pairing wrong often enough to poison training.

</div>
<div class="card">

### What a system must do

1. Detect characters.
2. Describe each crop **structurally**, not as one class per character.
3. Align predictions with the line text.
4. Use the alignment confidence to weight pseudo-labels.

</div>
</div>

<!--
1:35-2:35. The 0 in the third metric is the whole reason Weeks 9-11 exist. Emphasise that we never assign a character to a box by position.
-->


---
layout: default
class: pipeline

---

<div class="eyebrow">// Where we are</div>

# The pipeline, and the one gap

<div class="flow">
  <div class="flow-step done" v-click>Detect<div class="sub">Weeks 3–4</div></div>
  <div class="flow-arrow" v-click>→</div>
  <div class="flow-step done" v-click>Crop<div class="sub">Week 5</div></div>
  <div class="flow-arrow" v-click>→</div>
  <div class="flow-step done" v-click>Recognize IDS<div class="sub">Weeks 5–6</div></div>
  <div class="flow-arrow" v-click>→</div>
  <div class="flow-step done" v-click>Bidirectional decode<div class="sub">Week 7</div></div>
  <div class="flow-arrow" v-click>→</div>
  <div class="flow-step next" v-click>Align<div class="sub">Weeks 9–11</div></div>
  <div class="flow-arrow" v-click>→</div>
  <div class="flow-step next" v-click>Pseudo-label<div class="sub">Weeks 12–14</div></div>
</div>

<div class="legend">
  <span><span class="swatch done"></span> built and verified in this rebuild</span>
  <span><span class="swatch next"></span> next stage, plan at the end</span>
</div>

<div class="callout" v-click>

**The gap is deliberate.** Recognition stops at structurally plausible IDS strings. Nothing yet claims which box holds which character, because that requires sequence alignment, not a lookup.

</div>

<!--
2:35-3:20. Walk the flow left to right, then point at the gap. One line: everything before Align is done, everything after it is the rest of the course.
-->


---
layout: default
class: contract

---
layout: default
class: detection

---

<div class="eyebrow">// Detection I · Week 3</div>

# Train the detector on MTH, then ablate

| MTH1000 test | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| COCO-format baseline | 0.2251 | 0.0482 | 0.0106 | 0.0041 |
| Our single-class YOLO | **0.9824** | **0.9449** | **0.9617** | **0.6749** |

<div class="two-up">
<div class="card">

### What we did

- Converted MTH annotations to normalized YOLO rows.
- One class: *character*.
- 20 epochs at imgsz 1280 and batch 4, on a 10GB slice. The COCO-format row is the control.

</div>
<div class="card">

### What it means

- mAP50–95 of **0.6749** is a usable character detector, not a toy.
- Precision is far ahead of recall: the model misses characters more than it invents them.

</div>
</div>

<div class="mono small muted">// jobs 3216 (train) · 3217 (evaluate) · A100 10GB slice</div>

<!--
3:20-4:35. Name the metric meanings quickly: mAP50 is generous, mAP50-95 is the strict one. The COCO-format baseline row shows the pipeline was wired correctly before any tuning; it is not the group's model.
-->


---
layout: default
class: detection

---

<div class="eyebrow">// Detection II · Week 4</div>

# Fine-tune on Nôm, then evaluate on two sets

| Evaluation | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Nakagawa test, Week 4 model | 0.9929 | 0.9935 | **0.9940** | **0.8707** |
| NomNaOCR-86, Week 3 model | 0.9903 | 0.9841 | 0.9943 | 0.6467 |
| NomNaOCR-86, Week 4 model | 0.9856 | 0.9844 | 0.9944 | **0.7826** |

<div class="metric-row">
  <div class="metric accent"><div class="value">0.8707</div><div class="label">mAP50–95, Nakagawa test</div></div>
  <div class="metric accent"><div class="value">+0.136</div><div class="label">mAP50–95 on the 86-page set after fine-tuning</div></div>
  <div class="metric"><div class="value">467,276</div><div class="label">boxes in the handoff</div></div>
</div>

<div class="callout">

The handoff is **complete by construction**: 2,953 pages, 2,953 label files, 0 missing, 0 orphan, 0 empty. Pages where the detector found nothing keep an empty label file, so no page disappears downstream.

</div>

<!--
4:35-5:50. This slide is about our run: 0.9940 mAP50 and 0.8707 mAP50-95 on Nakagawa test, 0.7826 on the 86-page set. Handoff completeness is the part Week 7 depends on.
-->


---
layout: default
class: recognition

---

<div class="eyebrow">// Recognition I · Week 5</div>

# A character is a structure, not a class

<div class="cols">
<div>

```text
明  →  ⿰日月        direct IDS
洪  →  ⿰氵共        direct
    →  ⿰氵⿱⿱⿻十丨一八   expanded
```

An **IDS** is a prefix expression: an operator names the layout, then its operands. *Expanded* means every decomposable part is replaced recursively until only atoms remain.

</div>
<div class="card">

### Why this beats one class per character

- Rare characters share parts with common ones.
- A never-seen class is still *spellable*.
- The vocabulary is closed and checkable:

<div class="metric-row compact">
  <div class="metric"><div class="value">102,409</div><div class="label">dictionary entries</div></div>
  <div class="metric"><div class="value">469</div><div class="label">tokens = 12 IDC + 457 terminals</div></div>
  <div class="metric accent"><div class="value">0</div><div class="label">terminals missing</div></div>
</div>

</div>
</div>

<!--
5:50-7:00. Spell 洪 out loud. The 0 is the important part: closure was audited before any forward pass, so no character is unreachable in principle.
-->


---
layout: default
class: recognition

---

<div class="eyebrow">// Recognition I · Week 5 · coverage</div>

# 98.44% overall, but 100% of ideographs

<div class="metric-row">
  <div class="metric"><div class="value">460,432</div><div class="label">characters in 2,953 pages</div></div>
  <div class="metric"><div class="value">453,227</div><div class="label">covered by expanded IDS</div></div>
  <div class="metric"><div class="value">98.44%</div><div class="label">overall coverage</div></div>
  <div class="metric accent"><div class="value">100.00%</div><div class="label">ideograph-only coverage</div></div>
</div>

| What is missing | Occurrences | Distinct | Examples |
| --- | ---: | ---: | --- |
| NomNaTong private-use glyphs | 5,509 | 438 | U+F047C, U+F070B |
| Editorial punctuation | 1,689 | 3 | `#` 885, `?` 803, `…` 1 |
| Unicode replacement character | 7 | 1 | U+FFFD |
| **Ideographs** | **0** | **0** | — |

<div class="callout" v-click>

The naive reading "we lose 1.6% of the corpus" is wrong. No ideograph lacks an IDS. The misses are font-encoded glyphs and markers that no dictionary can fix, so the number a recognition plan should use is the **ideograph** one.

</div>

<!--
7:00-8:10. This slide is the template for every percentage later: ask what kind of thing is missing before believing the headline.
-->


---
layout: default
class: recognition

---

<div class="eyebrow">// Recognition II · Week 6</div>

# Look inside the model before letting it decide

<div class="cols">
<div>

### One Chinese reference

| Prefix | Top-1 | Probability |
| --- | --- | ---: |
| L2R `[sos]` | `⿰` | 0.999 |
| R2L `[eos]` | `月` | 0.999 |

`明` is `⿰日月`. Left-to-right predicts the **operator**; right-to-left predicts the **rightmost component**. They are the two ends of the sequence, not two views of one token.

</div>
<div class="card">

### Structural asymmetry, 97 boxes

| Quantity | L2R | R2L |
| --- | ---: | ---: |
| Top-1 is an operator | **76 / 97** | **0 / 97** |
| Mean top-1 probability | 0.897 | 0.849 |
| Top-1 probability < 0.5 | 8 | 13 |

A well-formed expanded IDS *begins* with an operator when compound, and never ends with one.

</div>
</div>

<!--
8:10-9:20. This is why Week 7 needs both directions: the L2R first step is nearly content-free, the R2L first step is real evidence.
-->


---
layout: default
class: decoder

---

<div class="eyebrow">// Recognition III · Week 7</div>

# Decode both ways, score both ways, keep the better

<div class="cols">
<div>

| Rule | L2R | R2L |
| --- | --- | --- |
| Start prefix | `sos` = 1 | `eos` = 2 |
| Stop when argmax is | `eos` | `sos` |
| Emitted tokens | exclude both | exclude both, **reversed** |
| `own` | sum of chosen log-probs, **including stop** | same |

```text
score = (own + cross) / max(len(tokens), 1) ** alpha
alpha = 1.0, tie keeps L2R
```

</div>
<div class="card">

### Verified, not assumed

- All **8** lab fixtures match exactly (4 greedy + 4 bidirectional).
- Randomized inputs cross-checked against the course reference implementation.
- When both directions agree, `own` of one **must** equal `cross` of the other:
  measured max deviation **9.8e-6** over **316,054** agreeing boxes, which is float32 rounding.
- Consequently, rounding labels **115,237** agreeing boxes as "R2L wins". They count as agreement, not wins.

</div>
</div>

<!--
9:20-10:35. The identity is the proof the scoring is right. The rounding consequence is a good "we checked the boring thing" moment.
-->


---
layout: default
class: results

---

<div class="eyebrow">// Recognition III · full handoff</div>

# All 467,276 boxes, decoded

<div class="metric-row">
  <div class="metric"><div class="value">2,953</div><div class="label">pages, none dropped</div></div>
  <div class="metric"><div class="value">467,276</div><div class="label">boxes = handoff total</div></div>
  <div class="metric"><div class="value">36 min</div><div class="label">215 boxes/s</div></div>
  <div class="metric"><div class="value">313 MB</div><div class="label">JSONL on /data, not Git</div></div>
</div>

| Recognition outcome | Our run |
| --- | ---: |
| Single Unicode candidate | 80.22% |
| Ambiguous, several candidates | 10.53% |
| Unmatched, no candidate | 9.25% |
| L2R / R2L agreement | 67.64% |

<div class="callout" v-click>

**Internal cross-check, not a baseline claim.** On the 316,054 boxes where both directions agree, each direction's `own` equals the other's `cross` to within **9.8e-6**: float32 rounding, exactly as the lab predicts. With no character labels for these crops, that identity is the strongest correctness evidence available. It is **not** an accuracy claim.

</div>

<!--
10:35-12:00. Lead with the cross-check, not the percentages. Say explicitly: we cannot compute character accuracy here, and we do not.
-->


---
layout: default
class: results

---

<div class="eyebrow">// Ablation · one page, 97 boxes</div>

# Is the second direction worth it?

| Metric | L2R only | R2L only | Bidirectional |
| --- | ---: | ---: | ---: |
| Agreement with beam search (50 boxes) | 39 | 38 | **42** |
| Unmatched IDS | 9 | 5 | **4** |
| Mean tokens | 5.07 | 5.02 | 5.16 |

- The two directions agree on **66 / 97** boxes.
- When they disagree (31 boxes), bidirectional keeps R2L 16 times and L2R 15 times: no bias.
- Bidirectional is the closest to beam search and halves unmatched sequences against L2R (9 → 4).

<div class="mono small muted">// small sample: decoder-behaviour evidence, not a benchmark</div>

<!--
12:00-12:40. Optional slide, cut it if time is short. One line: the second direction earns its place modestly.
-->


---
layout: default
class: errors

---

<div class="eyebrow">// Error analysis · concrete cases</div>

# What it gets wrong

| Kind | Page / box | Output | Candidates | Reading |
| --- | --- | --- | --- | --- |
| Unique | DVSKTT_thu_III_1a / 0 | `⿰⿱⿱丶一⿰丿𠃌⿱人⿱丶丶` | `於` | both directions agree, high confidence |
| Ambiguous | DVSKTT_thu_III_1a / 13 | `⿱⿻一人示` | `奈`, `奈` | one structure, two code points |
| Unmatched | DVSKTT_thu_III_1a / 11 | `⿰⿱丿㠯⿱一⿱十一` | — | L2R −0.849 beats R2L −1.066, no dictionary entry |

<div class="cols">
<div class="card">

### Failure modes we can name

- **Detection misses are tiny or at the edge.** On the 86-page set, 131 of 13,549 ground-truth boxes are missed. 24% of the misses are very short boxes, against 3% of all boxes. 14.5% touch a page edge, against 0.5%.
- **False positives are weak.** 178 unmatched predictions. 52% are tiny boxes. 97% have confidence below 0.8, and none is above 0.9.
- **Unmatched, 9.25%** is the largest bucket: structurally plausible, absent from the dictionary.
- **Repeats**: length normalization rewards long confident repeats (`說說說`, `來來` in the reference).
- **Length cap**: 2 dictionary characters need 95 and 81 tokens, more than `max_length = 63`.

</div>
<div class="card">

### What they imply

- Unmatched sequences are exactly where alignment context helps: the line text can veto a wrong structure.
- Ambiguity is the dictionary's, not the decoder's: `奈` and its compatibility form share one code point sequence.
- Ambiguity and unmatched outputs are kept, never dropped.

</div>
</div>

<!--
12:40-14:00. The unmatched rate is the honest headline weakness, and it is the motivation for Weeks 9-11.
-->


---
layout: default
class: failures

---
layout: default
class: plan

---

<div class="eyebrow">// Plan · Weeks 9–11</div>

# From boxes to labels

<div class="flow plan-flow">
  <div class="flow-step done" v-click>Boxes + lines<div class="sub">geometry</div></div>
  <div class="flow-arrow" v-click>→</div>
  <div class="flow-step next" v-click>Box-to-line<div class="sub">Week 9</div></div>
  <div class="flow-arrow" v-click>→</div>
  <div class="flow-step next" v-click>Two-level IDS DP<div class="sub">Week 10</div></div>
  <div class="flow-arrow" v-click>→</div>
  <div class="flow-step next" v-click>Confidence-weighted<div class="sub">Week 11</div></div>
  <div class="flow-arrow" v-click>→</div>
  <div class="flow-step outcome" v-click>Pseudo-labels<div class="sub">Weeks 12–14</div></div>
</div>

<div class="cols">
<div class="card">

### Deliverables, per the lab

- **Week 9:** box-to-line assignment module, validated on synthetic pages, then real data.
- **Week 10:** DP alignment verified against a hand-computed toy example.
- **Week 11:** confidence-weighted alignment plus the binary-flag baseline, on the team's full assigned subset.

</div>
<div class="card">

### Why alignment is the right next step

- Line text constrains character identity: a decoded IDS that cannot be a substring of the line is wrong.
- Alignment produces a **confidence** per box, which is exactly the weight pseudo-labeling needs.
- Evaluation is honest: CER, coverage, precision/recall by confidence band.

</div>
</div>

<!--
14:00-14:40. Keep it to three sentences: box-to-line, DP, weighted. The final rubric names CER, coverage and precision/recall by confidence band, so say those.
-->


---
layout: end
class: closing

---

<div class="eyebrow">// Takeaway</div>

# What we trust, and what we do not

<div class="cols">
<div>

### Trusted

- Detection is strong on both evaluation sets: 0.8707 and 0.7826 mAP50–95.
- The IDS vocabulary is closed; ideograph coverage is 100%.
- The bidirectional decoder reproduces all fixtures and the reference on random inputs.

</div>
<div>

### Not claimed

- No character accuracy for recognition.
- No box-to-character assignment yet.
- The ablation is 97 boxes, not a benchmark.

</div>
</div>

<div class="thanks">Thank you · questions</div>

<!--
14:40-15:00. End on the two-column honesty slide. If asked "what is your recognition accuracy", the answer is: not measurable yet, and here is exactly what would make it measurable (Weeks 9-11).
-->

---

<div class="eyebrow">// Appendix · How the work is organised</div>

# Two roots, one rule

<div class="cols">
<div>

| Where | What lives there |
| --- | --- |
| `/home/projectg4/alternativ` | code, scripts, tests, notebooks, small reports |
| `/data/projectg4/alternativ/lab-exercise` | datasets, models, weights, predictions, logs |
| `/data/shared/project2026` | course data, **read-only** |

</div>
<div class="card">

### Why it matters

- `/home` is 100% full: generated data must never land there.
- Weights, predictions and private configuration never enter Git.
- Every artifact in this talk is traceable to a Slurm job and a path.

<div class="mono small">git status → clean, always</div>

</div>
</div>

<!--
Appendix. Use only if asked how the work is organised.
-->


---

<div class="eyebrow">// Appendix · Honest failures</div>

# What broke, and what it taught us

| What happened | Cause | What we changed |
| --- | --- | --- |
| Job 3226 failed | unquoted env var with a space in the path | quote every export |
| Job 3227 failed | `COURSE_REPOSITORY` lost when the script was re-synced | declare it inside each `.sbatch` |
| Job 3228 failed | `vocab_size 471` vs 472 expected | read it from the vocabulary, never guess |
| Jobs 3229 / 3230 failed | notebook asserted `vocabulary[0] == '⿰'` and that both directions must agree | assert facts, not wishes: `vocabulary[0]` is `α` |
| Week 7 run crashed | `lengths` tensor built on CPU, mask on GPU | fixed; the CPU test could not catch it |
| Ablation report crashed | key ordering assumed `l2r~bidirectional` | sort the pair before keying |
| `test/ids_exp.txt` looked valid | it is a byte-identical **prefix**, truncated to 88,937 lines | pin the canonical path and hash |

<div class="callout">

The IDS confusion is the best example. We first concluded "there is nothing to merge". Measurement showed the shipped dictionary **is** the CJKVI + YiBai merge, with CJKVI authoritative. The lesson is the same in every row: check the artifact, not the story around it.

</div>

<!--
Appendix. Use only if asked what went wrong. Pick two rows, not all seven.
-->

