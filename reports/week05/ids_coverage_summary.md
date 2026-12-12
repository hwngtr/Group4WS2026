# Week 5 — corpus-wide IDS coverage

Corpus: `/data/shared/project2026/nomnaocr`

| Quantity | Value |
| --- | --- |
| Pages scanned | 2,953 |
| Characters (non-whitespace code points) | 460,432 |
| Covered by expanded IDS | 453,227 |
| Coverage | 98.44% |
| Coverage excluding punctuation/marker/PUA codepoints | 100.00% |
| Missing IDS occurrences | 7,205 |
| Distinct missing characters | 442 |
| Pages containing a missing character | 1,768 |

## What the gap is made of

| Category | Occurrences | Distinct | Most frequent |
| --- | ---: | ---: | --- |
| private-use | 5,509 | 438 | 󰑼 (U+F047C, 562), 󰜋 (U+F070B, 505), 󰘚 (U+F061A, 224) |
| punctuation | 1,689 | 3 | # (U+0023, 885), ? (U+003F, 803), … (U+2026, 1) |
| symbol | 7 | 1 | � (U+FFFD, 7) |

Only the `ideograph` row is a dictionary gap that a character identity could ever fix. `punctuation` covers editorial markers transcribed into the text (`#`, `?`), and `private-use` covers font-encoded glyph codes in the NomNaTong private range; neither is a recognition target, so the ideograph-only coverage above is the fair number to plan against.

## Inputs (used in place, never modified)

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `ids_exp.txt` | 3,795,347 | `9097ebdc17fc684c…` |
| `vocab_ids.txt` | 2,025 | `2e71480db4467ce9…` |

## 10 most frequent missing characters

| Character | Codepoint | Occurrences | Representative page |
| --- | --- | ---: | --- |
| # | U+0023 | 885 | `DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a` |
| ? | U+003F | 803 | `DVSKTT-1 Quyen thu/DVSKTT_thu_III_1b` |
| 󰑼 | U+F047C | 562 | `Luc Van Tien/nlvnpf-0059-002` |
| 󰜋 | U+F070B | 505 | `Luc Van Tien/nlvnpf-0059-067` |
| 󰘚 | U+F061A | 224 | `Luc Van Tien/nlvnpf-0059-005` |
| 󰋇 | U+F02C7 | 171 | `Luc Van Tien/nlvnpf-0059-005` |
| 󰱑 | U+F0C51 | 145 | `DVSKTT-3 Ban ky toan thu/DVSKTT_ban_toan_II_13b` |
| 󰠲 | U+F0832 | 144 | `Luc Van Tien/nlvnpf-0059-024` |
| 󰁮 | U+F006E | 142 | `DVSKTT-1 Quyen thu/DVSKTT_thu_II_4b` |
| 󰱇 | U+F0C47 | 137 | `DVSKTT-1 Quyen thu/DVSKTT_thu_VII_10a` |

Every page containing an OOV character, with per-character counts and both source paths, is listed under `page_details` in the JSON report next to this file.
