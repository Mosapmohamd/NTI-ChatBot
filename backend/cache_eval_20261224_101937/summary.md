threshold in use: 0.93   questions: 60

| | before (no cache) | after (cache) |
|---|---|---|
| mean ms | 12930 | 6717 |
| p50 ms | 13664 | 1334 |
| p95 ms | 24144 | 20813 |
| speedup (mean) | | x1.9 |

hit rate on questions that should hit : 56%
FALSE-HIT rate on look-alike negatives: 0%   (must be 0%)
wrong hits (cached answer cites other pages than a fresh one): 2 of 25 hits   (must be 0)
entity-guard rejects: 0
hits: 15281 ms -> 48 ms each
cost on a miss (the lookup): 231.0 ms
generations saved: 25

| kind | n | hit rate | before ms | after ms |
|---|---|---|---|---|
| negative | 15 | 0% | 10220 | 10437 |
| paraphrase | 21 | 24% | 14621 | 10857 |
| repeat | 12 | 83% | 13143 | 769 |
| repeat_variant | 12 | 83% | 13143 | 771 |

threshold sweep:
| threshold | hit rate (should hit) | wrong-group hits | false hits | false-hit rate |
|---|---|---|---|---|
| 0.80 | 80% | 0 | 3 | 20% |
| 0.81 | 80% | 0 | 3 | 20% |
| 0.82 | 80% | 0 | 3 | 20% |
| 0.83 | 80% | 0 | 3 | 20% |
| 0.84 | 80% | 0 | 3 | 20% |
| 0.85 | 80% | 0 | 3 | 20% |
| 0.86 | 78% | 0 | 1 | 7% |
| 0.87 | 76% | 0 | 1 | 7% |
| 0.88 | 71% | 0 | 1 | 7% |
| 0.89 | 71% | 0 | 0 | 0% |
| 0.90 | 67% | 0 | 0 | 0% |
| 0.91 | 64% | 0 | 0 | 0% |
| 0.92 | 58% | 0 | 0 | 0% |
| 0.93 | 56% | 0 | 0 | 0% |
| 0.94 | 56% | 0 | 0 | 0% |
| 0.95 | 53% | 0 | 0 | 0% |
| 0.96 | 53% | 0 | 0 | 0% |
| 0.97 | 53% | 0 | 0 | 0% |
| 0.98 | 49% | 0 | 0 | 0% |
| 0.99 | 44% | 0 | 0 | 0% |

suggested threshold (highest hit rate with 0 false and 0 wrong-group hits): 0.89