# SynapseIR comparative validation

All model scores below come from frozen development or external predictions. The independent technical test remains a separate evaluation.

## Fixed-pool development reranking

| Ranker | Expanded rank one | Legacy rank one | Expanded wins / losses (95% interval) | Legacy wins / losses (95% interval) |
| --- | --- | --- | --- | --- |
| Pretrained 0.6B | 50/77 | 46/50 | Reference | Reference |
| Graded partial 0.6B | 54/77 | 46/50 | 4 / 0 (+1.3 to +9.1 pp) | 0 / 0 (+0.0 to +0.0 pp) |
| Pretrained 4B | 53/77 | 47/50 | Reference | Reference |
| Ordinary 4B, seed 42 | 55/77 | 47/50 | 2 / 0 (+0.0 to +6.3 pp) | 0 / 0 (+0.0 to +0.0 pp) |
| Ordinary 4B, seed 7 | 54/77 | 47/50 | 1 / 0 (+0.0 to +4.0 pp) | 0 / 0 (+0.0 to +0.0 pp) |
| Ordinary 4B, seed 13 | 54/77 | 47/50 | 1 / 0 (+0.0 to +4.0 pp) | 0 / 0 (+0.0 to +0.0 pp) |

The expanded fixed cohort has 77 cases, including six no-answer cases. These fixed-pool counts use the total cohort as the denominator. The open tables use answerable conversations.

The matched local 4B graded experiment used a different 71-case expanded subset. Pretrained scored 54/71 expanded and 47/50 legacy, graded hard scored 53/71 and 46/50, and graded partial scored 53/71 and 48/50. [Paired local comparison](../experiments/final_checks/local_4070_summary.json)

## Shared open retrieval at depth 20

| Ranker | Known rank one | Known hit at 5 | Source-supported rank one | Unresolved at rank one | Original plus independent bounds | Known wins / losses (95% interval) | Source-audited paired bounds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pretrained 4B | 57/101 | 90/101 | 83/101 | 5 | 57 to 101 | Reference | Reference |
| Ordinary 4B, seed 42 | 59/101 | 90/101 | 84/101 | 4 | 59 to 101 | 4 / 2 (+0.0 to +4.3 pp) | +0 to +1 |
| Ordinary 4B, seed 7 | 60/101 | 90/101 | 84/101 | 4 | 60 to 101 | 4 / 1 (-3.1 to +6.4 pp) | +0 to +1 |
| Ordinary 4B, seed 13 | 59/101 | 90/101 | 84/101 | 4 | 59 to 101 | 3 / 1 (-3.1 to +5.0 pp) | +0 to +1 |
| Graded partial 4B | 55/101 | 90/101 | 83/101 | 4 | 55 to 101 | 3 / 5 (-4.6 to +3.2 pp) | -1 to +0 |
| Pretrained 0.6B | 45/101 | 86/101 | 73/101 | 14 | 45 to 100 | Reference | Reference |
| Graded partial 0.6B | 44/101 | 86/101 | 70/101 | 17 | 44 to 100 | 4 / 5 (-5.5 to +7.5 pp) | -5 to +2 |

## Shared open retrieval at depth 50

| Ranker | Known rank one | Known hit at 5 | Source-supported rank one | Unresolved at rank one | Original plus independent bounds | Known wins / losses (95% interval) | Source-audited paired bounds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pretrained 4B | 13/32 | 30/32 | 24/32 | 2 | 13 to 32 | Reference | Reference |
| Ordinary 4B, seed 42 | 13/32 | 30/32 | 25/32 | 1 | 13 to 32 | 1 / 1 (-8.8 to +9.4 pp) | +0 to +1 |
| Ordinary 4B, seed 7 | 13/32 | 30/32 | 25/32 | 1 | 13 to 32 | 1 / 1 (-8.8 to +9.4 pp) | +0 to +1 |
| Ordinary 4B, seed 13 | 13/32 | 30/32 | 25/32 | 1 | 13 to 32 | 1 / 1 (-8.8 to +9.4 pp) | +0 to +1 |
| Graded partial 4B | 13/32 | 30/32 | 24/32 | 1 | 13 to 32 | 1 / 1 (-9.4 to +9.4 pp) | -1 to +0 |
| Pretrained 0.6B | 16/32 | 27/32 | 26/32 | 2 | 16 to 32 | Reference | Reference |
| Graded partial 0.6B | 19/32 | 28/32 | 25/32 | 3 | 19 to 32 | 3 / 0 (+0.0 to +19.4 pp) | -1 to +0 |

Independent adjudications loaded: 0. Source-supported totals combine archival checks and any decisive independent judgments. The separate original-plus-independent bounds exclude provisional source assessments. Both ranges leave unresolved choices open. The paired intervals apply to known-reference rank one. Paired bounds apply to relevance and cancel shared unresolved choices. Depth 50 uses the stratified 32-case subset.

## FreshStack nugget benchmark

| Ranker | Rank one | Hit at 5 | nDCG at 10 | Wins / losses (95% interval) |
| --- | --- | --- | --- | --- |
| BM25 | 8/36 | 36/36 | 0.649 | Unavailable |
| Pretrained 0.6B | 10/36 | 34/36 | 0.643 | Reference |
| Graded partial 0.6B | 13/36 | 34/36 | 0.680 | 3 / 0 (+0.0 to +16.7 pp) |
| Pretrained 4B | 15/36 | 35/36 | 0.716 | Reference |
| Ordinary 4B | 15/36 | 35/36 | 0.717 | 0 / 0 (+0.0 to +0.0 pp) |
| Graded partial 4B | 15/36 | 35/36 | 0.719 | 0 / 0 (+0.0 to +0.0 pp) |
| Graded hard 4B | 15/36 | 35/36 | 0.720 | 0 / 0 (+0.0 to +0.0 pp) |
| BGE | 8/36 | 34/36 | 0.598 | Unavailable |

## ProCIS target-turn relevance

| Ranker | Rank one | Hit at 5 | nDCG at 10 | Wins / losses (95% interval) |
| --- | --- | --- | --- | --- |
| BM25 | 2/16 | 12/16 | 0.559 | Unavailable |
| Pretrained 0.6B | 5/16 | 16/16 | 0.670 | Reference |
| Graded partial 0.6B | 5/16 | 16/16 | 0.674 | 0 / 0 (+0.0 to +0.0 pp) |
| Pretrained 4B | 3/16 | 16/16 | 0.659 | Reference |
| Ordinary 4B | 3/16 | 16/16 | 0.659 | 0 / 0 (+0.0 to +0.0 pp) |
| Graded partial 4B | 3/16 | 16/16 | 0.652 | 0 / 0 (+0.0 to +0.0 pp) |
| Graded hard 4B | 4/16 | 16/16 | 0.676 | 1 / 0 (+0.0 to +18.8 pp) |
| BGE | 3/16 | 15/16 | 0.632 | Unavailable |

## Evidence status

- **Observed improvements.** Compact graded partial gained four expanded fixed-pool rank-one cases with zero losses. Its paired 95% interval is +1.3 to +9.1 percentage points. The same adapter gained three FreshStack cases with zero losses. Complete ProCIS prefixes gained three rank-one cases in each of the two uncapped 4B comparisons. The FreshStack and ProCIS intervals include zero.
- **Negative results.** All four 4B arms retrieved the same 15 full FreshStack answers first. The 1,024-token technical check improved evidence visibility and reduced rank-one success in all three trained arms. Collective ProCIS augmentation lost one paired rank-one case against ordinary augmentation.
- **Inconclusive.** The ordinary 4B adapter's provisional open gain remains small across seeds. Independent technical recommendation accuracy and joint satisfaction across real speakers require adjudication.

[Full experiment report](final_checks.md) | [Independent protocol](../data/final_checks/independent_test_intake.md)
