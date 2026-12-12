# Week 5 — what the CJKVI + YiBai merge is worth

The course ships `ids_exp.txt` already merged, so Week 5 asks teams to use it in place rather than merge again. This report measures the merge instead of assuming it.

| Quantity | Shipped `ids_exp.txt` | CJKVI-only expansion |
| --- | ---: | ---: |
| Dictionary entries | 102,409 | 88,937 |
| Characters covered | 453,227 | 453,133 |
| Coverage | 98.44% | 98.41% |
| Missing occurrences | 7,205 | 7,299 |
| Distinct missing characters | 442 | 451 |

## Value of the merge on this corpus

| Quantity | Value |
| --- | ---: |
| Characters supplied by YiBai (not in CJKVI) | 13,472 |
| …of those present in the corpus | 9 |
| Corpus occurrences recovered | 94 |
| Coverage gain | +0.0204 pp (94 / 460,432 positions) |

## Conflict policy, checked on the shipped file

On the 88,937 characters present in both dictionaries the shipped expansion is **byte-for-byte the CJKVI expansion**, so there is nothing to arbitrate and the documented rule is observed without excess: *CJKVI is authoritative; YiBai is fallback only when the character is absent from CJKVI.*

| Character | Shipped expansion | CJKVI-only expansion |
| --- | --- | --- |
| 七 | `⿻㇀乚` | `⿻㇀乚` |
| 万 | `⿱一⿰丿𠃌` | `⿱一⿰丿𠃌` |
| 上 | `⿱⺊一` | `⿱⺊一` |
| 不 | `⿱一③` | `⿱一③` |
| 一 | `一` | `一` |
| 丈 | `丈` | `丈` |

## Corollary for the coverage report

The 98.44% headline is a property of the dictionary the lecturer ships, not of this repository's work. The merge is already inside it, and the characters it contributes sit in Extension G/H/I and later blocks; the nine that actually occur in NomNaOCR are all Extension G. No further merge of the same two sources can move the number, because the remaining misses are NomNaTong private-use glyphs, editorial markers, and Unicode replacement characters.
