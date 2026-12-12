# Week 7 ablation - is the second direction worth it?

Page: `DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a`, 97 detector boxes, max length 63.

| Quantity | Value |
| --- | --- |
| l2r vs r2l token agreement | 66 / 97 |
| l2r vs bidirectional | 81 |
| r2l vs bidirectional | 82 |
| Directions disagree | 31 |
| Bidirectional keeps on disagreement | {'r2l': 16, 'l2r': 15} |
| Beam agreement (first 50 boxes) | l2r 39, r2l 38, bidirectional 42 |
| Unmatched IDS | l2r 9, r2l 5, bidirectional 4 |
| Mean tokens | l2r 5.07, r2l 5.02, bidirectional 5.16 |
| Decode time | 1.0 s |
| Beam time | 7.7 s for 50 boxes |

No character accuracy is claimed: the crops have no character labels, so these are decoder-behaviour comparisons only.
