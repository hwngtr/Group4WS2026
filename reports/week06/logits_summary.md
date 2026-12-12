# Week 6 — next-token logits on one detector page

## Configured recognizer

| Setting | Value |
| --- | --- |
| Checkpoint | `/data/projectg4/alternativ/lab-exercise/models/recognizer/litbttr.ckpt` |
| Checkpoint bytes | 79,784,922 |
| Checkpoint SHA256 | `fefcd077e18e59fbc15bbd864bf0cdaf8410139afe1dde00098448d4434e8996` |
| Vocabulary | `/data/projectg4/project-ws2026-week6/nom-ids/vocab_ids.txt` (469 tokens) |
| Checkpoint vocabulary (incl. PAD/SOS/EOS) | 472 |
| Special tokens | pad=0, sos=1, eos=2 |
| Preprocessing | {"expand_ratio": 1.2, "image_size": 128, "invert": true} |
| Device / batch | cuda:0 / 32 |
| Prefixes | ltr=[1], rtl=[2] |

## Page inspected

`DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a` — 283×450 px, 97 detector boxes, labels `/data/projectg4/alternativ/lab-exercise/predictions/week05-one-page/labels/DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a.txt`.

## First-token agreement between directions

Top-1 token identical for both prefixes on 16/97 boxes (16.5%); the rest start from different ends of the IDS sequence.

## First 3 boxes, top-5 each way

**box 0** (conf 0.917984)

| direction | rank | token | token id | logit | probability |
| --- | ---: | --- | ---: | ---: | ---: |
| ltr | 1 | ⿱ | 28 | 19.9162 | 0.999934 |
| rtl | 1 | 㔾 | 62 | 15.4417 | 0.997730 |
| ltr | 2 | ⿰ | 27 | 10.0203 | 0.000050 |
| rtl | 2 | 巳 | 169 | 8.3971 | 0.000870 |
| ltr | 3 | 㔾 | 62 | 7.6017 | 0.000004 |
| rtl | 3 | 心 | 182 | 7.0852 | 0.000234 |
| ltr | 4 | ⿸ | 35 | 6.6832 | 0.000002 |
| rtl | 4 | 乚 | 97 | 6.9028 | 0.000195 |
| ltr | 5 | ⿳ | 30 | 6.3735 | 0.000001 |
| rtl | 5 | 也 | 101 | 6.6081 | 0.000145 |

**box 1** (conf 0.913482)

| direction | rank | token | token id | logit | probability |
| --- | ---: | --- | ---: | ---: | ---: |
| ltr | 1 | ⿱ | 28 | 17.1395 | 0.996196 |
| rtl | 1 | 人 | 110 | 15.5485 | 0.991754 |
| ltr | 2 | ⿰ | 27 | 11.1128 | 0.002404 |
| rtl | 2 | 八 | 116 | 10.5004 | 0.006368 |
| ltr | 3 | ⿳ | 30 | 10.4034 | 0.001183 |
| rtl | 3 | 乚 | 97 | 7.5918 | 0.000347 |
| ltr | 4 | ⿸ | 35 | 7.2557 | 0.000051 |
| rtl | 4 | 丿 | 86 | 7.4504 | 0.000302 |
| ltr | 5 | 言 | 273 | 6.7580 | 0.000031 |
| rtl | 5 | 犬 | 232 | 6.8203 | 0.000161 |

**box 2** (conf 0.913254)

| direction | rank | token | token id | logit | probability |
| --- | ---: | --- | ---: | ---: | ---: |
| ltr | 1 | ⿱ | 28 | 19.9935 | 0.999945 |
| rtl | 1 | 㔾 | 62 | 15.7625 | 0.998431 |
| ltr | 2 | ⿰ | 27 | 9.8952 | 0.000041 |
| rtl | 2 | 巳 | 169 | 8.5752 | 0.000755 |
| ltr | 3 | 㔾 | 62 | 7.3645 | 0.000003 |
| rtl | 3 | 心 | 182 | 6.2758 | 0.000076 |
| ltr | 4 | ⿳ | 30 | 6.8247 | 0.000002 |
| rtl | 4 | 也 | 101 | 6.1313 | 0.000066 |
| ltr | 5 | ⿸ | 35 | 6.3626 | 0.000001 |
| rtl | 5 | 口 | 144 | 5.9788 | 0.000056 |

## Reference crops

| Reference | Input | Direction | Top-1 | Top-2 | Top-3 |
| --- | --- | --- | --- | --- | --- |
| chinese | 明 | ltr | ⿰ (0.999) | ⿱ (0.001) | 日 (0.000) |
| chinese | 明 | rtl | 月 (0.999) | 𠃛 (0.000) | 目 (0.000) |
| nom-detector-crop | box 0 | ltr | ⿱ (1.000) | ⿰ (0.000) | 㔾 (0.000) |
| nom-detector-crop | box 0 | rtl | 㔾 (0.998) | 巳 (0.001) | 心 (0.000) |

No `greedy_search` or free-running decode is used here: every record comes from a single-token prefix, so these are teacher-forced next-token scores, not a transcription.
