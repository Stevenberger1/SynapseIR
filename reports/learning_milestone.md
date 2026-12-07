# SynapseIR substantial learning experiment

The 100-scenario technical passes did not improve 4B rank one on the legacy or expanded development sets. Compact FollowIR training gained **two known first recommendations on the 71 answerable expanded cases in each of two seeds**, with no observed improvement on the shared open pools. The expanded development benchmark includes corpus-retrieved alternatives that differ from the closed diagnostic cases solved by both pretrained models.

## Training data and corrected labels

The primary cohort grew from **167 to 300 technical scenarios** with **437 candidate documents**. The 133 new cases cover 29 additional API families, including numerical optimization, sparse and signal operations, table transformations, model evaluation and graph algorithms. Each admitted case has a direct API contract with at least two independently failing candidate patterns. The builder rejects duplicate patterns within a family and caps each family at six cases. There are 138 scenarios with multiple accepted documents. Public signatures give repeatable labels for direct callable options, but these tasks still contain more API-option language than naturally occurring discussions. The model sees source docstrings and signatures. [Pinned expansion and source manifest](../experiments/learning/expansion.json) · [Blind training review](../data/learning/blind_training_expansion.json)

Public questions and one original proposal also yielded three behavior-checked supplements. These distinguish direct sparse input from per-class weighting, covariance output from bounded optimization, and synchronized list unpacking from reshaping. The supplement contains original dialogue and links to the discussions. These cases are separate from the 300 cases available to the training scheduler. The reversal builder verifies 77 opposite-compatibility pairs across 20 pools. Each reversing candidate has an explicit contradiction in the opposite case. [Task-first supplement](../data/learning/task_first_supplement.json) · [Verified reversal candidates](../data/learning/verified_reversals.json)

The versioned corrected snapshot applies **322 requirement-cell transitions** using Redis 7.2.0 command contracts, PostgreSQL 17 documentation, and executable CPython 3.11.9 and NumPy 2.4.6 checks. It promotes XREADGROUP on one Redis scenario and subprocess.check_call on one timeout-and-failure scenario. The audit found **58 verified incompatibilities and 46 unresolved cases** among 104 model-mined provisional nonmatches. The two added positives lie outside that flagged set. Unresolved candidates carry weight .25 in the graded loss unless a separate requirement explicitly contradicts the request. The conventional loss omits them from definitive negative pairs. The correction-focused schedule changes target values or weights in 50 of its 100 groups while keeping candidate IDs and update order fixed. [Applied changes](../experiments/learning/label_corrections.json) · [Blind correction batches](../data/learning/blind_corrections.json)

## Evaluation protocol

The legacy benchmark keeps its 50 requests and original fixed candidates. The expanded benchmark combines **54 predeclared corpus requests** and **23 prior closed diagnostics**, for **77 requests**, 71 answerable and six with jointly incompatible requirements. It includes version changes, dialogue revisions, named configuration constraints and plausible competing sources. For the 54 corpus requests, the study retrieves alternatives and inserts any missing reference positive into the fixed pool. The Qwen top-two-section hybrid with BM25 also generates open pools without that insertion. Reference sources for the 54 authored tasks are disjoint from technical training candidates. The source anchors were checked against the indexed snapshot. Other retrieved documents still need relevance review. [Corpus development cases](../data/learning/development_open.json) · [Frozen candidate rankings](../experiments/learning/retrieval.json)

Open reranking uses a separate stratified 16-case slice, split evenly between legacy and corpus-authored requests. At depths 20 and 50, both Qwen sizes see exactly the same candidate URLs, inputs and passages. Lower-depth scores are restricted to the first 20 retrieved URLs. Known-positive ranking, retrieval coverage, top unjudged candidates, explicit incompatibilities and no-answer false acceptance are reported separately. A zero logit-gap threshold is shared across the diagnostic runs. The independent final split is still pending. [Priority open review](../data/learning/blind_top_open_review.json) · [Final-set validator](../scripts/freeze_reviewed_test.py)

The candidate generator finds **50/51** known positives at depth 20 and **51/51** at depth 50 on the authored answerable requests. The missing depth-20 candidate is Redis BITFIELD_RO at rank 26. The original 50-case counts are **41/50** and **48/50**. A separate source review inspected 25 newly retrieved alternatives and found 11 valid sources, five partials, four incompatibilities, three ambiguous cases and two pages with insufficient indexed evidence. Two alternate GitHub pages document both matrix expansion and parallelism limits. The pinned RandomForestClassifier is a valid alternative for two scikit-learn requests, including the request for native missing-value support. Redis TTL distinguishes missing keys but reports seconds. The host-file and prepared-statement dialogues omit the intended platform, so solutions in Kubernetes and SQLite C require adjudication. The frozen benchmark counts keep the original references. [Targeted source review](../experiments/learning/open_source_spot_review.json)

### Matched optimization

The main technical runs use 100 distinct scenarios from older and new families. Conventional and graded arms use the same candidate order, inputs and updates. The conventional loss ranks known positives above verified negatives, while graded listwise also uses partial coverage. All primary runs use the same BF16 base for the corresponding model, rank-8 query/value LoRA, context budget of 512 tokens and learning rate of 0.00003. Both 4B arms finished a pass on one RTX 3080 in roughly 127 seconds of training each, with checkpoints at updates 25 and 50.

| Source arm | Technical groups | FollowIR groups | Candidate exposures | Optimizer updates |
|---|---:|---:|---:|---:|
| Technical | 100 | 0 | 300 | 50 |
| FollowIR | 0 | 150 | 300 | 50 |
| Mixed | 50 | 75 | 300 | 50 |

Groups are distinct within each pass. The exposure budget counts scored passages, including repeated documents across different scenarios. The technical schedule uses 185 unique candidate documents and 43 recorded family or topic groups. The FollowIR-only schedule uses 300 distinct documents, and the mixed schedule uses 272. Each update accumulates two technical triples or three FollowIR pairs. FollowIR provides synthetic binary supervision on allowlisted tracks. Source type and supervision granularity vary together in this comparison. [Schedules and checkpoint traces](../experiments/learning/)

## Fixed-pool results

| Model and supervision | Legacy Full@1 /50 | Expanded Full@1 /71 | Expanded Hit@5 /71 | Expanded nDCG@10 | False accepts /6 |
|---|---:|---:|---:|---:|---:|
| Qwen 0.6B pretrained | 46 | 50 | 69 | .860 | 5 |
| Qwen 0.6B conventional | 45 | 50 | 69 | .861 | 5 |
| Qwen 0.6B graded technical | 45 | 51 | 69 | .865 | 5 |
| Qwen 0.6B graded FollowIR | 46 | 52 | 69 | .871 | 5 |
| Qwen 0.6B graded FollowIR, seed 7 | 46 | 52 | 69 | .870 | 5 |
| Qwen 0.6B graded mixed | 44 | 52 | 69 | .867 | 5 |
| Qwen 0.6B correction-focused schedule, original labels | 46 | 52 | 69 | .871 | 6 |
| Qwen 0.6B correction-focused schedule, updated labels | 45 | 50 | 69 | .858 | 5 |
| Qwen 0.6B graded with no-answer groups | 45 | 49 | 69 | .851 | 5 |
| Qwen 4B pretrained | 47 | 54 | 71 | .898 | 6 |
| Qwen 4B conventional | 47 | 53 | 71 | .891 | 6 |
| Qwen 4B graded technical | 47 | 53 | 71 | .893 | 6 |

The 4B adapters each lose one correct first recommendation on the expanded set and leave all 50 legacy rank-one outcomes unchanged. The compact graded technical arm recovers one expanded case and loses one legacy case. None of those three training comparisons improves the original rank-one score or changes the 25/33 paired source-case successes. Those pairs use independently labeled requests with different correct sources. They include earlier provisional requirement changes and four newly scored source contrasts, so they are a descriptive measure of changed recommendations. [Predictions, family scores and paired outcomes](../experiments/learning/summary.json)

The spot review adds six legitimate first recommendations for each of the three 4B arms, leaving their order unchanged. Coverage on expanded cases with a judged first recommendation is .982 over 55 available judgments for pretrained 4B and .981 over 54 for either adapted 4B arm. The coverage denominator varies because many open-source candidates have provisional or incomplete judgments. The zero-gap policy sometimes rejects known satisfying results too. Of 54 known correct 4B pretrained first recommendations, 52 are accepted at zero. [Spot review](../experiments/learning/open_source_spot_review.json)

| Authored family | Answerable | Compact pretrained | Compact graded | Compact FollowIR | 4B pretrained | 4B graded |
|---|---:|---:|---:|---:|---:|---:|
| Docker | 8 | 3 | 4 | 3 | 4 | 4 |
| GitHub Actions | 7 | 2 | 2 | 2 | 3 | 3 |
| Go database APIs | 6 | 5 | 5 | 6 | 5 | 5 |
| Go language versions | 4 | 4 | 4 | 4 | 4 | 4 |
| Kubernetes configurations | 7 | 4 | 4 | 5 | 5 | 5 |
| Python runtime | 6 | 6 | 6 | 6 | 5 | 5 |
| Redis commands | 6 | 3 | 3 | 3 | 2 | 2 |
| SQLite transactions and queries | 7 | 3 | 3 | 3 | 6 | 5 |

The compact FollowIR gain at seed 42 comes from one Go database case and one Kubernetes configuration case. Seed 7 repeats the aggregate gain and retains the pretrained legacy and open counts. Mixing technical and FollowIR data recovers two expanded cases but loses two legacy cases, with no gain in known open rank-one counts. Both model sizes retain a ceiling on the 20 answerable closed diagnostics. The authored corpus tasks supply the differences in the table. [Complete family metrics and paired outcomes](../experiments/learning/summary.json)

Applying the source corrections to the matched compact schedule changes expanded rank one from 52 to 50 and legacy rank one from 46 to 45. It reduces false acceptance on the six explicit no-answer requests from six to five, while reducing accepted known-correct expanded recommendations from 49 to 46. The labeled facts should remain corrected. This particular use of the corrected labels and uncertainty weights does not improve recommendation accuracy. [Original-label control](../experiments/learning/correction-control-compact-eval.json) · [Corrected-label arm](../experiments/learning/correction-study-compact-eval.json)

The no-answer arm replaced 12 answerable training groups with source-checked incompatible API registries. It kept the optimizer order and 300 candidate exposures matched. A binary classification term trained the model to reject all three candidates in each of those groups. Expanded false acceptance stayed at **5/6**, expanded rank one fell from **51 to 49**, and open rank one fell from **7 to 5**. The no-answer requests in training constrain the available API registry. The evaluation also covers naturally incompatible requests in other technical domains. This first absolute-supervision recipe did not transfer to those requests. [No-answer training judgments](../data/learning/no_answer_training.json) · [No-answer evaluation](../experiments/learning/no-answer-compact-eval.json)

On the same 28 preselected answerable requests, compact graded rank one is **20, 20, 20** at zero, 25 and 50 updates. The 4B values are **20, 19, 20**. The training losses improve over the latter part of each pass, but that does not translate into better rank one on this slice. The loss traces average consecutively seen training groups. The conventional and graded objectives have different scales.

![Training loss and matched 28-case development checkpoint curves](figures/learning_curves.png)

## Open retrieval results

The top-20 pool contains a known positive on **13/16** cases. The top-50 pool contains one on **15/16**. The table gives known Full@1 and known Hit@5 as counts over 16. The last column includes additional positives from the targeted review, so it remains a lower bound.

| Ranker | Depth 20 Full@1 / Hit@5 | Depth 50 Full@1 / Hit@5 | Depth 50 first hits including spot review |
|---|---:|---:|---:|
| Qwen 0.6B pretrained | 7 / 11 | 7 / 12 | 10 |
| Qwen 0.6B conventional | 7 / 11 | 7 / 11 | 10 |
| Qwen 0.6B graded technical | 7 / 11 | 7 / 12 | 10 |
| Qwen 0.6B FollowIR | 7 / 11 | 7 / 12 | 10 |
| Qwen 0.6B FollowIR, seed 7 | 7 / 11 | 7 / 12 | 10 |
| Qwen 0.6B mixed | 7 / 11 | 7 / 11 | 10 |
| Qwen 0.6B correction-focused control | 7 / 12 | 7 / 12 | 10 |
| Qwen 0.6B corrected labels | 7 / 11 | 7 / 11 | 10 |
| Qwen 0.6B graded with no-answer groups | 5 / 11 | 5 / 11 | 8 |
| Qwen 4B pretrained | 4 / 12 | 4 / 14 | 9 |
| Qwen 4B conventional | 4 / 12 | 4 / 14 | 9 |
| Qwen 4B graded technical | 4 / 12 | 4 / 14 | 9 |

Depth 50 improves Hit@5 for both pretrained rankers on the shared slice. First-place counts stay unchanged. The verified additional sources reduce the apparent rank-one difference between the two sizes from three cases to one. The study has no open rank-one gain for graded 4B or compact FollowIR, even where fixed-pool rank-one results differ. Full open precision and rejection metrics need independent judgments on the remaining first recommendations. [Open scores, retrieval coverage and error attribution](../experiments/learning/summary.json) · [Blind adjudication packet](../data/learning/blind_top_open_review.json)

## ProCIS

Nine new collective development cases test overlapping reference topics, opposed requirements and one-source compatibility. Positive evidence was checked in the ProCIS Wikipedia excerpts. Articles from the earlier evaluation and the 180 prepared training slots were excluded from the new candidate pools. The retrieved alternatives await adjudication. No ProCIS augmentation training was run this milestone. [Source-checked draft](../data/learning/procis_development.json) · [Blind collective review](../data/learning/blind_procis_review.json)

## Research decisions

Retain the Qwen section hybrid and the corrected training facts. The next decision depends on independently judging high-ranked alternatives and clarifying technology scope in ambiguous requests. FollowIR is a candidate for further compact-model study because its small fixed-pool gain repeated, although neither seed improved known open rank one or no-answer rejection. The prepared verified reversals were kept for a separate training comparison. The current technical schedules give no reason to increase epoch count on the same groups. A final benchmark and independent ProCIS labels remain open.

The PC holds all 20 new adapter checkpoints, the versioned datasets and the shared evaluation plan. Their SHA-256 checks passed, and the fixed and open candidate IDs matched across all 12 main scored model states. The university worker scratch directory was removed after verification. [Reproduction commands](../README.md#reproduce-the-substantial-learning-experiments)
