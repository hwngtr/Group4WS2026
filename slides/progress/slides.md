---
theme: default
title: Weekly Progress - Nom OCR Rebuild
info: |
  Group 4 weekly progress slides, Weeks 1-8, VGU WS 2026.
class: cover
colorSchema: dark
transition: slide-left
mdc: true
layout: cover
---

<div class="hero">

<div class="eyebrow">// VGU · WS 2026 · Hán-Nôm OCR · Group 4</div>

# Weekly progress<br>Weeks 1–8

<div class="hero-sub">One slide per week: what we did, what came out, what fought back, and what we would try next. Every number is from a recorded run.</div>

<div class="hero-meta">
  <span>Midterm · Week 8</span>
  <span class="sep"></span>
  <span>Repo: /home/projectg4/alternativ</span>
</div>

</div>

<!--
Progress deck, not the midterm talk. One slide per week, 20-30 s each if presented.
-->

---
layout: default
class: week
---

<div class="eyebrow">// Week 1 · Orientation</div>

# Workspace boundaries and the first Slurm run

<div class="metric-row">
  <div class="metric"><div class="value">2911</div><div class="label">first Slurm job (CPU)</div></div>
  <div class="metric"><div class="value">5</div><div class="label">verified page triplets</div></div>
  <div class="metric accent"><div class="value">3</div><div class="label">roots: /home, /data, read-only corpus</div></div>
</div>

<div class="cols">
<div>

### Activities

- Split hand-written code (`/home/projectg4`) from generated data (`/data/projectg4`).
- Read one page triplet: image, line labels, detection boxes.
- Rendered overlays to check the annotations by eye.

</div>
<div>

### Results

- Five verified triplets and overlays in `reports/week01/`.
- Every artifact traceable to a job id and a path.

### Challenges · new idea

`/home` is 100% full, so nothing generated may land there. Idea: treat **job id + path** as the provenance unit.

</div>
</div>

---
layout: default
class: week
---

<div class="eyebrow">// Week 2 · Foundations</div>

# Full-corpus EDA and edit distance

<div class="metric-row">
  <div class="metric"><div class="value">2,953</div><div class="label">pages analysed</div></div>
  <div class="metric"><div class="value">4</div><div class="label">distance metrics + CER</div></div>
  <div class="metric"><div class="value">2929</div><div class="label">Slurm job</div></div>
</div>

<div class="cols">
<div>

### Activities

- Full NomNaOCR EDA: page sizes, character inventory, line lengths.
- Implemented Hamming, Levenshtein, OSA and LCS, plus CER.

</div>
<div>

### Results

- `reports/week02/eda_audit.json`, 5/5 distance tests.
- Rare character variants confirm the long tail is real.

### Challenges · new idea

Nôm scoring has caveats (variants, private-use glyphs), so a single accuracy number hides too much. Idea: **fix the metric before the model**.

</div>
</div>

---
layout: default
class: week
---

<div class="eyebrow">// Week 3 · Detection I</div>

# A single-class detector on MTH, with ablations

<div class="metric-row">
  <div class="metric"><div class="value">0.9617</div><div class="label">mAP50, MTH1000 test</div></div>
  <div class="metric"><div class="value">0.6749</div><div class="label">mAP50–95</div></div>
  <div class="metric"><div class="value">0.9824 / 0.9449</div><div class="label">precision / recall</div></div>
</div>

<div class="cols">
<div>

### Activities

- Converted MTH annotations to normalized YOLO rows, one class: *character*.
- Trained YOLO11n on MTH1200/1000 and ran controlled ablations (jobs 3216, 3217).

</div>
<div>

### Results

| | mAP50 | mAP50–95 |
| --- | ---: | ---: |
| COCO-format baseline | 0.0106 | 0.0041 |
| **Ours** | **0.9617** | **0.6749** |

### Challenges · new idea

The 10GB slice forces batch/imgsz tradeoffs. Idea: **an ablation, not one lucky run**.

</div>
</div>

---
layout: default
class: week
---

<div class="eyebrow">// Week 4 · Detection II</div>

# Adapt to Nôm, then hand off every page

<div class="metric-row">
  <div class="metric"><div class="value">0.9940</div><div class="label">Nakagawa test mAP50</div></div>
  <div class="metric"><div class="value">0.8707</div><div class="label">mAP50–95</div></div>
  <div class="metric accent"><div class="value">467,276</div><div class="label">boxes handed off</div></div>
</div>

<div class="cols">
<div>

### Activities

- Fine-tuned the MTH detector on TUAT-Nakagawa (job 3218).
- External evaluation on the 86-page Nôm set (jobs 3219, 3221).
- Full-corpus label handoff over 2,953 pages (job 3224).

</div>
<div>

### Results

- Nakagawa test: mAP50 **0.9940**, mAP50–95 **0.8707**.
- 86-page set: mAP50–95 **0.6467 → 0.7826**.
- Handoff: 2,953 images / 2,953 label files, 0 missing, 0 orphan.

### Challenges · new idea

Empty pages must keep an empty label file, or downstream loses them. Idea: **the manifest is the contract**.

</div>
</div>

---
layout: default
class: week
---

<div class="eyebrow">// Week 5 · Recognition I</div>

# IDS structure, coverage, and the first crops

<div class="metric-row">
  <div class="metric"><div class="value">98.44%</div><div class="label">IDS coverage, 2,953 pages</div></div>
  <div class="metric accent"><div class="value">100%</div><div class="label">ideograph-only coverage</div></div>
  <div class="metric"><div class="value">97</div><div class="label">unlabeled crops exported</div></div>
</div>

<div class="cols">
<div>

### Activities

- Audited expanded IDS over 460,432 characters (job 3233).
- Exported one page of detector crops with a JSON/TSV manifest.
- Recorded five zi.tools checks; measured the dictionary's provenance (job 3234).

</div>
<div>

### Results

- 7,205 misses: 5,509 private-use, 1,689 punctuation, 7 U+FFFD, **0 ideographs**.
- The shipped dictionary is already CJKVI + YiBai (CJKVI wins 88,937/88,937), worth 94 corpus positions.

### Challenges · new idea

We first thought there was nothing to merge; measurement corrected us. Idea: **ask what kind of code point is missing before believing a percentage**.

</div>
</div>

---
layout: default
class: week
---

<div class="eyebrow">// Week 6 · Recognition II</div>

# Look inside the recognizer before decoding

<div class="metric-row">
  <div class="metric"><div class="value">194</div><div class="label">top-5 records, 97 boxes × 2 directions</div></div>
  <div class="metric"><div class="value">0.999 / 0.999</div><div class="label">明: ⿰ (L2R) / 月 (R2L)</div></div>
  <div class="metric accent"><div class="value">76 / 0</div><div class="label">top-1 operator: L2R / R2L</div></div>
</div>

<div class="cols">
<div>

### Activities

- Configured the pinned LitBTTR checkpoint and vocabulary.
- Inspected next-token logits for Chinese, Nôm and one detector page.
- Committed an executed notebook as the deliverable.

</div>
<div>

### Results

- L2R predicts the layout operator first; R2L predicts a real component.
- Mean top-1 probability 0.897 (L2R) vs 0.849 (R2L).

### Challenges · new idea

`vocab_size 471` was rejected against 472, and five jobs failed before a clean one (3232). Idea: **inspect before asking the model to decide**.

</div>
</div>

---
layout: default
class: week
---

<div class="eyebrow">// Week 7 · Recognition III</div>

# Build the decoder, then run the whole corpus

<div class="metric-row">
  <div class="metric"><div class="value">8 / 8</div><div class="label">lab fixtures exact</div></div>
  <div class="metric"><div class="value">467,276</div><div class="label">boxes decoded in 36 min</div></div>
  <div class="metric accent"><div class="value">80.22%</div><div class="label">single Unicode candidate</div></div>
</div>

<div class="cols">
<div>

### Activities

- Greedy L2R/R2L from `next_token_logits`, cross re-scoring, length-normalized choice.
- Per-page deduplication and multi-candidate IDS→Unicode lookup.
- Full Week 4 handoff run (job 3243) and direction ablation (job 3246).

</div>
<div>

### Results

- 215 boxes/s; 9.25% unmatched, 10.53% ambiguous, 67.64% direction agreement.
- On agreeing boxes `own` equals the opposite `cross` to 9.8e-6: float rounding, as predicted.
- Bidirectional agrees with beam search 42/50, vs 39 (L2R) and 38 (R2L).

### Challenges · new idea

A CPU/GPU device bug and a report key bug were caught by runs, not by unit tests. Idea: **verify an optimization against the reference** (encoder cache: 2.9e-6).

</div>
</div>

---
layout: default
class: week
---

<div class="eyebrow">// Week 8 · Midterm</div>

# Where we are now

<div class="metric-row">
  <div class="metric"><div class="value">47</div><div class="label">tests passing</div></div>
  <div class="metric"><div class="value">9</div><div class="label">commits in the rebuild repo</div></div>
  <div class="metric accent"><div class="value">17</div><div class="label">midterm slides</div></div>
</div>

<div class="cols">
<div>

### Ready

- Detection, recognition and decoding all run end to end.
- Every number in the slides comes from a recorded job.
- The midterm deck is in `slides/midterm/`.

</div>
<div>

### Not ready

- The GitHub remote and TA access: the repo has **no remote yet**.
- Team-member contributions: placeholders in the deck.
- Alignment (Weeks 9–11) is planned, not built.

### Next

Box-to-line assignment, then two-level DP alignment, then confidence-weighted pseudo-labels.

</div>
</div>
