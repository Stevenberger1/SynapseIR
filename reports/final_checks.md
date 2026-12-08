# SynapseIR final-stage research checks

The experiments use development comparisons and two locked external diagnostics. The independent technical final test is ready for collection and scoring. Its case authors, reviewers and final labels are still pending.

## Graded partial negatives on Qwen 4B

The two graded arms on the RTX 4070 used 100 training cases, 300 exposures and 50 updates. The three arms used the same Windows environment, batch size, 512-token inputs and fixed candidate pools.

| Qwen 4B arm | Expanded fixed pool | Legacy fixed pool |
|---|---:|---:|
| Pretrained | 54/71 | 47/50 |
| Graded hard negatives | 53/71 | 46/50 |
| Graded partial negatives | 53/71 | 48/50 |

The graded arms got exactly the same 53 expanded cases correct. Partial-negative sampling improved two legacy cases relative to hard negatives, with zero legacy regressions. The graded-partial adapter scored the shared open pools on the university worker. It and pretrained 4B each had 83 source-supported rank-one results on the same 101 answerable queries at depth 20. The possible paired effect is -1 to 0 cases after accounting for unresolved top-ranked alternatives. [RTX 4070 experiment and telemetry](../experiments/final_checks/local_4070_summary.json) | [Open and external results](../experiments/final_checks/final_comparisons.json)

## Open retrieval and seed replication

### Candidate depth 20

| Qwen ranker | Known reference at 1 | Known hit at 5 | Source-supported at 1 | Unresolved at 1 | Paired possible change vs pretrained |
|---|---:|---:|---:|---:|---:|
| Pretrained 4B | 57/101 | 90/101 | 83/101 | 5 | Reference |
| Ordinary 4B, seed 42 | 59/101 | 90/101 | 84/101 | 4 | 0 to +1 |
| Ordinary 4B, seed 7 | 60/101 | 90/101 | 84/101 | 4 | 0 to +1 |
| Ordinary 4B, seed 13 | 59/101 | 90/101 | 84/101 | 4 | 0 to +1 |
| Graded partial 4B | 55/101 | 90/101 | 83/101 | 4 | -1 to 0 |

### Candidate depth 50

| Qwen ranker | Known reference at 1 | Known hit at 5 | Source-supported at 1 | Unresolved at 1 | Paired possible change vs pretrained |
|---|---:|---:|---:|---:|---:|
| Pretrained 4B | 13/32 | 30/32 | 24/32 | 2 | Reference |
| Ordinary 4B, seed 42 | 13/32 | 30/32 | 25/32 | 1 | 0 to +1 |
| Ordinary 4B, seed 7 | 13/32 | 30/32 | 25/32 | 1 | 0 to +1 |
| Ordinary 4B, seed 13 | 13/32 | 30/32 | 25/32 | 1 | 0 to +1 |
| Graded partial 4B | 13/32 | 30/32 | 24/32 | 1 | -1 to 0 |

The three ordinary seeds averaged 59.33 known-reference first ranks out of 101, with a sample standard deviation of 0.58 cases.

The 83 source assessments include 38 supported alternatives, 12 partial matches, 10 incompatible sources and 23 unresolved judgments. The independent packet contains 87 pairs across 65 conversations. It adds 4 first-ranked pairs exposed by these runs. The follow-up source notes also cover those pairs. Independent judgments received so far total 0.

Depth 20 covers 104 conversations with 101 answerable ones. A known reference was present in the depth-20 pool in 91 of the 101. The depth-50 run uses a stratified subset of 32 answerable cases. The documented known-reference metrics use the previous judgments. Source-supported counts additionally credit provisionally verified alternatives. They are lower bounds under the provisional source labels. Possible paired differences let each unresolved top choice count either way and cancel identical choices by the compared systems. They have a different interpretation from the family-bootstrap intervals on the known-reference comparison.

The provisional audit used the archived candidate documents. A source can satisfy the requests even when the selected passage omits relevant evidence. Reviewers can use `data/raw/final_augmented_blind_review.json`, which withholds model order and provisional verdicts. [First 10 source notes](../data/final_checks/open_source_review.json) | [Remaining 73 and follow-up source notes](../data/final_checks/open_source_review_round2.json) | [Original blind packet](../data/completion/blind_open_completion.json)

Seed 42 is the original ordinary 4B control. Seed 7 and seed 13 retain its 100 training groups, group membership and labels, and change optimization seed and update order. The replication runs use a separate 127-case fixed-pool protocol. Its 77 expanded cases differ from the 71-case expanded subset in the local graded comparison above.

| Qwen 4B ranker | Expanded fixed pool | Legacy fixed pool | Expanded wins / losses vs pretrained |
|---|---:|---:|---:|
| Pretrained | 53/77 | 47/50 | Reference |
| Seed 42 | 55/77 | 47/50 | 2 / 0 |
| Seed 7 | 54/77 | 47/50 | 1 / 0 |
| Seed 13 | 54/77 | 47/50 | 1 / 0 |

At depth 20 all five open rankers accepted all three no-answer cases at the zero-margin threshold. These three cases motivate a distinct rejection evaluation on the independent test.

## Trained context length

| Trained ranker | 512-token rank one | 1,024-token rank one | Wins / losses at 1,024 |
|---|---:|---:|---:|
| Graded partial compact Qwen | 21/28 | 20/28 | 2 / 3 |
| Ordinary Qwen 4B | 22/28 | 21/28 | 2 / 3 |
| Graded partial Qwen 4B | 23/28 | 21/28 | 2 / 4 |

Across the same 219 candidate exposures, increasing the budget made 23 of 67 evidence anchors visible, up from 14. Truncated exposures fell from 215 to 188. All three rankers lost rank-one successes overall, and their paired bootstrap intervals span zero. Keep 512 tokens as the registered fixed setting for the independent technical comparison. [Context results](../experiments/final_checks/final_comparisons.json)

## External comparison

| Ranker | FreshStack full at 1 | FreshStack nugget coverage at 1 | FreshStack nDCG@10 | ProCIS rank one | ProCIS graded nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 8/36 | 0.379 | 0.649 | 2/16 | 0.559 |
| Pretrained Qwen 0.6B | 10/36 | 0.445 | 0.643 | 5/16 | 0.670 |
| Graded partial Qwen 0.6B | 13/36 | 0.487 | 0.680 | 5/16 | 0.674 |
| Pretrained Qwen 4B | 15/36 | 0.580 | 0.716 | 3/16 | 0.659 |
| Ordinary Qwen 4B | 15/36 | 0.580 | 0.717 | 3/16 | 0.659 |
| Graded partial Qwen 4B | 15/36 | 0.580 | 0.719 | 3/16 | 0.652 |
| Graded hard Qwen 4B | 15/36 | 0.580 | 0.720 | 4/16 | 0.676 |
| BGE | 8/36 | 0.466 | 0.598 | 3/16 | 0.632 |

On FreshStack, all four 4B variants got the same 15 cases right at rank one. The trained compact model gained three cases with zero rank-one regressions. Its family-bootstrap interval for the difference spans 0 to 16.7 percentage points across the three domains.

### Speaker context at the standard setting

| Ranker | Opener only | Observed prefix | Prefix rank-one wins / losses |
|---|---:|---:|---:|
| BM25 | 1/16 | 2/16 | 1 / 0 |
| Pretrained Qwen 4B | 2/16 | 3/16 | 1 / 0 |
| Ordinary Qwen 4B | 2/16 | 3/16 | 1 / 0 |
| Graded partial Qwen 4B | 2/16 | 3/16 | 1 / 0 |
| Graded hard Qwen 4B | 2/16 | 4/16 | 2 / 0 |

The standard Qwen query cap of 250 tokens cuts 5 of the 16 observed prefixes and 2 of the 16 openers. The follow-up sets the context budget to 2,048, disables the query cap and verifies that every conversation and article input fit. Both views use the same articles and context budget.

| Ranker at 2,048 tokens | Opener only | Full prefix | Prefix rank-one wins / losses | Opener / prefix graded nDCG@10 |
|---|---:|---:|---:|---:|
| Pretrained Qwen 4B | 2/16 | 5/16 | 3 / 0 | 0.579 / 0.682 |
| Ordinary Qwen 4B | 2/16 | 5/16 | 3 / 0 | 0.581 / 0.685 |

Both 4B arms gained the same three cases with the full conversation at the uncapped setting. The paired bootstrap interval spans 0 to 37.5 percentage points. This supports using complete prefixes for the ProCIS diagnostic. The independent technical test has a separate context setting and endpoint.

### ProCIS-trained compact models on the natural holdout

| Training arm | Grade-2 article at rank one | Graded nDCG@10 | Rank-one wins / losses vs pretrained |
|---|---:|---:|---:|
| Pretrained compact | 5/16 | 0.670 | Reference |
| Original ProCIS | 4/16 | 0.654 | 0 / 1 |
| Ordinary augmentation | 4/16 | 0.655 | 0 / 1 |
| Collective augmentation | 3/16 | 0.631 | 0 / 2 |

The three specialist adapters share 180 training groups and 233 distinct article titles. The natural holdout shares zero exact article titles and zero conversation IDs with those groups. The collective adapter lost one paired case against the ordinary augmentation arm. Its 16-case result leaves a wide interval for the difference.

FreshStack covers 36 technical questions split evenly across Godot, Laravel and YOLO. The 208 frozen question-candidate exposures include a full-nugget document and a partial document judged nonrelevant to another nugget. The result is shared-pool reranking using the publisher's model-generated nugget judgments. It does not estimate FreshStack's original corpus-level retrieval metric. [Dataset card](https://huggingface.co/datasets/freshstack/queries-oct-2024) | [Frozen pool manifest](../experiments/final_checks/freshstack_reservation.json)

ProCIS uses 16 previously unused test conversations with two or more observed speakers. The target turn is withheld. Both views use identical document pools combining judged Wikipedia articles and lexical distractors. Rank one credits a published grade-2 article. The graded nDCG uses all original qrel grades. These grades describe target-turn relevance. A separate requirement-level annotation is needed to measure whether one document satisfies several participants at once. The private source and conversation packet is `data/raw/final_procis_blind_review.json`. [ProCIS release](https://github.com/algoprog/ProCIS) | [Cohort provenance](../experiments/final_checks/procis_natural.json)

## Final technical test

Use pretrained Qwen 4B as the primary reference and the already selected ordinary seed-42 adapter as the primary comparison. Seeds 7 and 13 are sensitivity checks. The repeatable development difference is small, and the graded-partial 4B arm ties the source-supported baseline count. Prioritize the 87 blinded relevance judgments and an independent test freeze before further adapter sweeps. The sampled no-answer failures warrant an independently adjudicated rejection subset.

Use independently authored, naturally occurring technical discussions, and freeze the source-family-disjoint cases with two reviewers and an adjudicator. Evaluate joint satisfaction at rank one as the primary endpoint. Record open retrieval opportunity and calibrated no-answer behavior when the corresponding inputs are available. [Intake, freeze and scoring commands](../data/final_checks/independent_test_intake.md)

## Run verification

The final queue completed 45 scoring runs and two training repeats on the university worker, one RTX 3080 at a time. It used approximately 43 minutes of elapsed time. All 66 returned files, including predictions, checkpoints, optimizer states and logs, passed SHA-256 verification on the PC. The worker staging directory and the local upload archive were removed after verification. The final summary recomputes candidate-level results against the frozen plans. [Machine-readable full results](../experiments/final_checks/final_comparisons.json)
