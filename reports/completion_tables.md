# SynapseIR completion results

An em dash denotes an unmeasured cell or a denominator of zero. Earlier matched studies are explicitly labeled. Known hit counts use the frozen relevance references. The open source-supported count supplements those references with the targeted author source checks. Independent judgments, when available, have their own denominator. Paired intervals use 2,000 family-resampled bootstrap draws against the corresponding pretrained model.

## Model comparison on the 71 answerable expanded fixed cases

| Method | Qwen 0.6B | Qwen 4B |
| --- | --- | --- |
| Pretrained on the current scorer | 50/71 | 53/71 |
| Pretrained from the earlier matched study | 50/71 | 54/71 |
| Conventional technical from the earlier matched study | 50/71 | 53/71 |
| Graded technical from the earlier matched study | 51/71 | 53/71 |
| Verified technical, 100 unique | 47/71 | 54/71 |
| Verified technical, 200 unique | 45/71 | 54/71 |
| Largest verified technical cohort | 44/71 | 55/71 |
| FollowIR, 150 groups with seed 42 | 52/71 | 54/71 |
| Mixed | 52/71 | 54/71 |
| Sequential | 51/71 | 54/71 |
| Verified counterfactual with graded supervision | 48/71 | 53/71 |
| Verified counterfactual with conventional supervision | 49/71 | 54/71 |
| Verified partial negatives | 54/71 | — |
| Requirement-balanced negatives | 54/71 | — |
| Highest new single-run LoRA score | 54/71 (partial-compact) | 55/71 (reversal-control-4b) |

## Dataset size and actual training exposures

| Run | Unique | Groups | Updates | Distinct docs | Families | Exposures | Positives | Verified negatives | Expanded Full@1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| repeat100-compact | 100 | 200 | 100 | 180 | 47 | 600 | 202 | 398 | 47/71 |
| repeat100-partial-compact-100 | 100 | 200 | 100 | 189 | 47 | 600 | 202 | 398 | 51/71 |
| repeat100-partial-compact-50 | 100 | 100 | 50 | 189 | 47 | 300 | 101 | 199 | 53/71 |
| scale-4b-100 | 200 | 200 | 100 | 211 | 47 | 600 | 201 | 399 | 54/71 |
| scale-4b-137 | 273 | 273 | 137 | 217 | 48 | 806 | 280 | 526 | 55/71 |
| scale-4b-50 | 100 | 100 | 50 | 180 | 47 | 300 | 101 | 199 | 54/71 |
| scale-compact-100 | 200 | 200 | 100 | 211 | 47 | 600 | 201 | 399 | 45/71 |
| scale-compact-137 | 273 | 273 | 137 | 217 | 48 | 806 | 280 | 526 | 44/71 |
| scale-compact-50 | 100 | 100 | 50 | 180 | 47 | 300 | 101 | 199 | 47/71 |
| scale-partial-compact-100 | 200 | 200 | 100 | 223 | 47 | 600 | 201 | 399 | 53/71 |
| scale-partial-compact-137 | 273 | 273 | 137 | 228 | 48 | 806 | 280 | 526 | 54/71 |
| scale-partial-compact-50 | 100 | 100 | 50 | 189 | 47 | 300 | 101 | 199 | 53/71 |

## Fixed-pool results, including behavioral and artificial training

| Run | Legacy Full@1 | Expanded Full@1 | Expanded Hit@5 | nDCG@10 | Judged coverage | Paired 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| artificial-compact | 45/50 | 47/71 | 69/71 | 0.843 | 0.979 (48) | -10.3 to +1.4 pp |
| balanced-compact | 45/50 | 54/71 | 69/71 | 0.882 | 0.982 (55) | +1.4 to +9.9 pp |
| behavior-compact | 44/50 | 49/71 | 69/71 | 0.857 | 0.971 (51) | -4.3 to +0.0 pp |
| downweighted-compact | 43/50 | 48/71 | 69/71 | 0.848 | 0.980 (49) | -8.2 to +2.8 pp |
| followir-4b | 46/50 | 54/71 | 71/71 | 0.900 | 0.982 (55) | +0.0 to +4.2 pp |
| followir-compact-seed13 | 46/50 | 51/71 | 69/71 | 0.863 | 0.981 (52) | -2.9 to +6.0 pp |
| hard-compact | 46/50 | 53/71 | 69/71 | 0.875 | 0.981 (54) | -1.4 to +9.6 pp |
| mixed-4b | 47/50 | 54/71 | 71/71 | 0.898 | 0.982 (55) | +0.0 to +4.2 pp |
| partial-compact | 46/50 | 54/71 | 69/71 | 0.878 | 0.982 (55) | +1.4 to +9.9 pp |
| partial-compact-seed13 | 45/50 | 54/71 | 69/71 | 0.877 | 0.982 (55) | +1.4 to +9.9 pp |
| partial-compact-seed7 | 46/50 | 53/71 | 69/71 | 0.876 | 0.981 (54) | -1.4 to +9.6 pp |
| pretrained-4b | 47/50 | 53/71 | 71/71 | 0.894 | 0.981 (54) | — |
| pretrained-compact | 46/50 | 50/71 | 69/71 | 0.861 | 0.971 (52) | — |
| repeat100-compact | 42/50 | 47/71 | 69/71 | 0.837 | 0.980 (49) | -8.6 to -1.3 pp |
| repeat100-partial-compact-100 | 44/50 | 51/71 | 69/71 | 0.862 | 0.981 (52) | -5.8 to +8.5 pp |
| repeat100-partial-compact-50 | 45/50 | 53/71 | 69/71 | 0.873 | 0.981 (54) | -1.4 to +9.6 pp |
| reversal-4b | 46/50 | 53/71 | 71/71 | 0.891 | 0.981 (54) | -4.2 to +4.1 pp |
| reversal-compact | 45/50 | 48/71 | 69/71 | 0.850 | 0.970 (50) | -6.8 to +0.0 pp |
| reversal-control-4b | 47/50 | 55/71 | 71/71 | 0.900 | 0.982 (56) | +0.0 to +6.8 pp |
| reversal-control-compact | 44/50 | 48/71 | 69/71 | 0.851 | 0.970 (50) | -6.8 to +0.0 pp |
| reversal-conventional-4b | 46/50 | 54/71 | 71/71 | 0.895 | 0.982 (55) | -3.0 to +5.9 pp |
| reversal-conventional-compact | 44/50 | 49/71 | 69/71 | 0.853 | 0.980 (50) | -5.9 to +4.0 pp |
| scale-4b-100 | 47/50 | 54/71 | 71/71 | 0.897 | 0.982 (55) | -2.9 to +5.9 pp |
| scale-4b-137 | 46/50 | 55/71 | 71/71 | 0.901 | 0.982 (56) | -2.8 to +8.1 pp |
| scale-4b-50 | 47/50 | 54/71 | 71/71 | 0.896 | 0.982 (55) | +0.0 to +4.2 pp |
| scale-compact-100 | 42/50 | 45/71 | 69/71 | 0.826 | 0.978 (46) | -15.3 to +1.3 pp |
| scale-compact-137 | 43/50 | 44/71 | 69/71 | 0.826 | 0.957 (46) | -16.2 to -1.5 pp |
| scale-compact-50 | 43/50 | 47/71 | 69/71 | 0.845 | 0.969 (49) | -8.6 to -1.3 pp |
| scale-partial-compact-100 | 45/50 | 53/71 | 69/71 | 0.871 | 0.981 (54) | -2.9 to +10.8 pp |
| scale-partial-compact-137 | 44/50 | 54/71 | 69/71 | 0.878 | 0.982 (55) | +0.0 to +11.1 pp |
| scale-partial-compact-50 | 46/50 | 53/71 | 69/71 | 0.877 | 0.981 (54) | -1.4 to +9.6 pp |
| sequential-4b | 47/50 | 54/71 | 71/71 | 0.898 | 0.982 (55) | +0.0 to +4.2 pp |
| sequential-compact | 45/50 | 51/71 | 69/71 | 0.863 | 0.981 (52) | -2.9 to +6.0 pp |

## Direct comparisons on expanded fixed pools

| Control → intervention | Improved cases | Regressed cases | Paired 95% interval |
| --- | --- | --- | --- |
| scale-compact-50 → hard-compact | 6 | 0 | +2.8 to +14.9 pp |
| scale-compact-50 → artificial-compact | 1 | 1 | -4.5 to +4.2 pp |
| scale-compact-50 → behavior-compact | 2 | 0 | +0.0 to +6.8 pp |
| scale-compact-50 → downweighted-compact | 1 | 0 | +0.0 to +4.5 pp |
| hard-compact → partial-compact | 1 | 0 | +0.0 to +4.3 pp |
| partial-compact → balanced-compact | 1 | 1 | +0.0 to +0.0 pp |
| repeat100-compact → scale-compact-100 | 1 | 3 | -8.0 to +2.9 pp |
| mixed-4b → sequential-4b | 0 | 0 | +0.0 to +0.0 pp |
| repeat100-partial-compact-50 → repeat100-partial-compact-100 | 0 | 2 | -7.2 to +0.0 pp |
| repeat100-partial-compact-100 → scale-partial-compact-100 | 2 | 0 | +0.0 to +6.8 pp |
| scale-partial-compact-50 → scale-partial-compact-137 | 1 | 0 | +0.0 to +4.2 pp |
| reversal-control-compact → reversal-compact | 0 | 0 | +0.0 to +0.0 pp |
| reversal-compact → reversal-conventional-compact | 2 | 1 | -2.9 to +6.6 pp |
| reversal-control-4b → reversal-4b | 0 | 2 | -6.8 to +0.0 pp |
| reversal-4b → reversal-conventional-4b | 1 | 0 | +0.0 to +4.3 pp |

## Additional seeds

| Run | Legacy Full@1 | Expanded Full@1 |
| --- | --- | --- |
| followir-compact (earlier study) | 46/50 | 52/71 |
| followir-seed7-compact (earlier study) | 46/50 | 52/71 |
| followir-compact-seed13 | 46/50 | 51/71 |
| partial-compact (seed 42) | 46/50 | 54/71 |
| partial-compact-seed13 | 45/50 | 54/71 |
| partial-compact-seed7 | 46/50 | 53/71 |

## Context and passage selection on the shared diagnostic

| Run | Known Full@1 | Truncated candidate passages | Visible evidence anchors |
| --- | --- | --- | --- |
| context-4b-1024 | 22/28 | 188 | 23/67 |
| context-4b-512 | 22/28 | 215 | 14/67 |
| context-compact-1024 | 21/28 | 188 | 23/67 |
| context-compact-2048 | 21/28 | 0 | 25/67 |
| context-compact-512 | 19/28 | 215 | 14/67 |
| context-focused-4b | 21/28 | 198 | 17/67 |
| context-focused-compact | 17/28 | 11 | 23/67 |

## Open recommendation on identical candidates

| Ranker | Depth | Cases | Reference retrieved | Known Full@1 | Known Hit@5 | Source-supported Full@1 | Unresolved first | Independent adjudication Full@1 | Paired 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adapted-4b | 20 | 104 | 91/101 | 59/101 | 90/101 | 68/101 | 27/101 | — | +0.0 to +4.3 pp |
| adapted-4b | 50 | 32 | 31/32 | 13/32 | 30/32 | 21/32 | 7/32 | — | -8.8 to +9.4 pp |
| adapted-compact | 20 | 104 | 91/101 | 44/101 | 86/101 | 48/101 | 49/101 | — | -5.5 to +7.5 pp |
| adapted-compact | 50 | 32 | 31/32 | 19/32 | 28/32 | 23/32 | 7/32 | — | +0.0 to +19.4 pp |
| pretrained-4b | 20 | 104 | 91/101 | 57/101 | 90/101 | 65/101 | 30/101 | — | — |
| pretrained-4b | 50 | 32 | 31/32 | 13/32 | 30/32 | 20/32 | 8/32 | — | — |
| pretrained-compact | 20 | 104 | 91/101 | 45/101 | 86/101 | 50/101 | 47/101 | — | — |
| pretrained-compact | 50 | 32 | 31/32 | 16/32 | 27/32 | 21/32 | 9/32 | — | — |

## Open retrieval and relevance accounting

| Ranker | Depth | Known reference absent | Known reference present below first | Source-checked alternatives at first | Unresolved version alias at first | Known incompatible at first | False accepts on no-answer cases |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adapted-4b | 20 | 10 | 32 | 9 | 9 | 3 | 3 |
| adapted-4b | 50 | 1 | 18 | 8 | 0 | 3 | 0 |
| adapted-compact | 20 | 10 | 47 | 4 | 12 | 1 | 3 |
| adapted-compact | 50 | 1 | 12 | 4 | 0 | 0 | 0 |
| pretrained-4b | 20 | 10 | 34 | 8 | 10 | 3 | 3 |
| pretrained-4b | 50 | 1 | 18 | 7 | 0 | 3 | 0 |
| pretrained-compact | 20 | 10 | 46 | 5 | 10 | 1 | 3 |
| pretrained-compact | 50 | 1 | 15 | 5 | 0 | 0 | 0 |

## Paired depth changes on the shared 32-case subset

| Ranker | Known reference at 20 | Known reference at 50 | Full@1 from 20 | Full@1 from 50 | Changed first document | Improved cases | Regressed cases |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adapted-4b | 29/32 | 31/32 | 13/32 | 13/32 | 1 | 0 | 0 |
| adapted-compact | 29/32 | 31/32 | 19/32 | 19/32 | 0 | 0 | 0 |
| pretrained-4b | 29/32 | 31/32 | 13/32 | 13/32 | 1 | 0 | 0 |
| pretrained-compact | 29/32 | 31/32 | 16/32 | 16/32 | 0 | 0 | 0 |

## Reversal and paraphrase diagnostics

| Ranker | Pairs | Direction A | Direction B | Both directions | Correct paraphrase | Explicit incompatible first |
| --- | --- | --- | --- | --- | --- | --- |
| pretrained-4b | 6 | 5 | 5 | 4 | 5 | 2 |
| pretrained-compact | 6 | 5 | 4 | 4 | 4 | 1 |
| reversal-4b | 6 | 5 | 5 | 4 | 5 | 2 |
| reversal-compact | 6 | 5 | 4 | 4 | 3 | 1 |
| reversal-control-4b | 6 | 5 | 5 | 4 | 5 | 2 |
| reversal-control-compact | 6 | 5 | 4 | 4 | 4 | 1 |
| reversal-conventional-4b | 6 | 5 | 5 | 4 | 5 | 2 |
| reversal-conventional-compact | 6 | 5 | 4 | 4 | 3 | 1 |

## No-answer calibration with one excluded family

| Ranker | Answerable | No answer | Known correct accepts at zero | Known correct accepts calibrated | False accepts at zero | False accepts calibrated |
| --- | --- | --- | --- | --- | --- | --- |
| pretrained-4b | 20 | 10 | 14 | 12 | 10 | 9 |
| pretrained-compact | 20 | 10 | 13 | 11 | 9 | 9 |

## ProCIS matched augmentation

| Arm | Training exposures | Ordinary Full@1 | Ordinary nDCG@10 | Collective Full@1 | Collective nDCG@10 | Collective no-answer false accepts |
| --- | --- | --- | --- | --- | --- | --- |
| collective | 360 | 19/42 | 0.730 | 15/20 | 0.908 | 1/2 |
| ordinary | 360 | 19/42 | 0.732 | 16/20 | 0.926 | 1/2 |
| original | 360 | 19/42 | 0.731 | 16/20 | 0.926 | 1/2 |
| pretrained | 0 | 20/42 | 0.739 | 15/20 | 0.908 | 1/2 |
