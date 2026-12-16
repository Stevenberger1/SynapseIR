# SynapseIR midterm evidence

**What the evidence supports**

- The strongest open-retrieval pipeline is BM25 + Qwen Embedding, RRF top 20, then Qwen3-Reranker-4B. The known full match comes first in 57 of 101 answerable cases, against 38 for RRF alone.
- On the 0.6B model, coverage-graded targets raised fixed-pool Full@1 from 47/71 to 53/71 with cases, candidates and budget held constant. The 47/71 control was itself below the pretrained model (50/71), so the gain over pretrained is 3 to 4 cases.
- That gain did not appear on the 4B model or in open retrieval.
- No model can yet decide that nothing matches. At a zero threshold, pretrained 4B accepted a document in every no-answer case.

All results are on development data. The independent final test was not opened, and no model was trained for this report. Labels are provisional source checks, with no independent human judgments.

**Terms.** *Full@1*: the known fully matching document is ranked first. *Hit@k*: it is in the top k. *Coverage@1*: the share of requirements met by the first document. *Verified partial*: meets at least one requirement and is verified not to meet them all. *Exposure*: one passage scored during training.

## 1. Results

### 1.1 Open retrieval, 101 answerable cases

Each method searches the corpus. Rerankers reorder the same RRF top 20. The other 3 of the 104 cases have no answer and are in section 3.

| Method | Full@1 | Hit@5 | Hit@20 | Source-checked Full@1 | First document unresolved |
|---|---:|---:|---:|---:|---:|
| BM25 | 23 | 53 | 76 | 34 | 65 |
| Qwen Embedding 0.6B | 31 | 63 | 89 | 37 | 60 |
| RRF | 38 | 74 | 91 | 49 | 50 |
| RRF + BGE | 33 | 72 | 91 | 49 | 46 |
| RRF + zero-shot Qwen3 0.6B | 18 | 45 | 91 | 20 | 81 |
| RRF + pretrained Qwen 0.6B | 45 | 86 | 91 | 73 | 14 |
| RRF + coverage-graded Qwen 0.6B | 44 | 86 | 91 | 70 | 17 |
| RRF + pretrained Qwen 4B | 57 | 90 | 91 | 83 | 5 |
| RRF + ordinary LoRA Qwen 4B | **59** | 90 | 91 | **84** | 4 |

![Open retrieval](figures/08_open_retrieval.png)

- **Uncertainty.** Against RRF, pretrained 4B wins 31 cases and loses 12 (McNemar p = .005). The 95% interval that resamples whole case families is −6.2 to +32.8 points. Cases within a family are related, so describe the gain as promising, not established.
- **Known-reference and source-checked scores answer different questions.** Full@1 counts one known document. The source-checked score also counts other documents provisionally verified as full matches.
- **Do not rank all methods by the source-checked column.** Checking is nearly complete for 4B and incomplete for BM25, dense, RRF, BGE and zero-shot. If every unresolved first document were valid, RRF would reach 99 and pretrained 4B 88.
- **Older 65 and 68 source-supported counts** became 83 and 84 because more alternatives were checked. The models did not change.

Source: [open_retrieval_results.csv](data/open_retrieval_results.csv)

### 1.2 Fixed candidate pools, 71 answerable expanded and 50 legacy cases

Every method scores the same supplied candidates. All adapters used LoRA rank 8, learning rate 3e-5, 512 tokens, 50 updates and 300 exposures. Seed is 42 unless stated. Intervals and p-values compare with the pretrained model in the same study.

| Study | Model | Training | Expanded /71 | Legacy /50 | Wins/losses | 95% CI, points | p |
|---|---|---|---:|---:|---:|---:|---:|
| A | 0.6B | Pretrained | 50 | 46 | | | |
| A | 0.6B | Conventional pairwise LoRA | 50 | 45 | 0/0 | 0 to 0 | 1 |
| A | 0.6B | Listwise LoRA, near-binary targets | 51 | 45 | 1/0 | 0 to +4.1 | 1 |
| A | 0.6B | FollowIR only, seeds 42 and 7 | 52, 52 | 46, 46 | 2/0, 2/0 | 0 to +6.9 | .5 |
| A | 0.6B | Mixed technical and FollowIR | 52 | 44 | 2/0 | 0 to +6.8 | .5 |
| B | 0.6B | Pretrained | 50 | 46 | | | |
| B | 0.6B | Listwise, binary targets | 47 | 43 | 0/3 | −8.6 to −1.3 | .25 |
| B | 0.6B | Coverage-graded targets, hard negatives | 53 | 46 | 4/1 | −1.4 to +9.6 | .375 |
| B | 0.6B | Coverage-graded, verified partial negatives, seed 42 | **54** | 46 | 4/0 | +1.4 to +9.9 | .125 |
| B | 0.6B | Same, seed 7 | 53 | 46 | 4/1 | −1.4 to +9.6 | .375 |
| B | 0.6B | Same, seed 13 | 54 | 45 | 4/0 | +1.4 to +9.9 | .125 |
| B | 0.6B | FollowIR only, seed 13 | 51 | 46 | 2/1 | −2.9 to +6.0 | 1 |
| A | 4B | Pretrained | 54 | 47 | | | |
| A | 4B | Conventional pairwise LoRA | 53 | 47 | 0/1 | −4.2 to 0 | 1 |
| A | 4B | Listwise LoRA, near-binary targets | 53 | 47 | 0/1 | −4.2 to 0 | 1 |
| B | 4B | Pretrained | 53 | 47 | | | |
| B | 4B | Ordinary LoRA, seed 42 | **55** | 47 | 2/0 | 0 to +6.8 | .5 |
| B | 4B | FollowIR only | 54 | 46 | 1/0 | 0 to +4.2 | 1 |
| B | 4B | Mixed technical and FollowIR | 54 | 47 | 1/0 | 0 to +4.2 | 1 |
| C | 4B | Pretrained | 54 | 47 | | | |
| C | 4B | Coverage-graded, hard negatives | 53 | 46 | 0/1 | −4.4 to 0 | 1 |
| C | 4B | Coverage-graded, verified partial negatives | 53 | 48 | 0/1 | −4.4 to 0 | 1 |

A is the learning study, B the completion study and C the local RTX 4070 study. Pretrained 4B scores 53 or 54 because scoring setup changes one near-tied case. Ordinary 4B seeds 7 and 13 each scored 54 ([comparative_validation.md](../comparative_validation.md)).

**Denominator.** Some project files and slide 14 report 50/77 → 54/77. Six of the 77 cases have no answer and cannot be counted correct by this metric. Use **50/71 → 54/71 (70.4% → 76.1%, +5.6 points)**.

Sources: [fixed_pool_results.csv](data/fixed_pool_results.csv) has every run with its seed, groups, exposures and experiment file.

### 1.3 What changed between the experiments

| Study, model | The change | Held constant | Expanded /71 | Legacy /50 | Wins/losses | 95% CI, points |
|---|---|---|---:|---:|---:|---:|
| A, 0.6B | Pairwise → listwise loss | Cases, candidates, targets | 50 → 51 | 45 → 45 | 1/0 | 0 to +4.1 |
| A, 4B | Pairwise → listwise loss | Cases, candidates, targets | 53 → 53 | 47 → 47 | 0/0 | 0 to 0 |
| **B, 0.6B** | **Binary → coverage-graded targets** | **Cases, candidates, listwise loss** | **47 → 53** | **43 → 46** | **6/0** | **+2.8 to +14.9** |
| B, 0.6B | Hard → verified partial negatives | Cases, coverage targets | 53 → 54 | 46 → 46 | 1/0 | 0 to +4.3 |
| B, 0.6B | Listwise → pairwise loss, reversal data | Cases, candidates, targets | 48 → 49 | 45 → 44 | 2/1 | −2.9 to +6.6 |
| B, 4B | Listwise → pairwise loss, reversal data | Cases, candidates, targets | 53 → 54 | 46 → 46 | 1/0 | 0 to +4.3 |
| C, 4B | Hard → verified partial negatives | Cases, coverage targets | 53 → 53 | 46 → 48 | 0/0 | 0 to 0 |

![Supervision contrasts](figures/07_supervision_contrasts.png)

**Reconciling 50 vs 51 with 47 → 53 → 54.** Both sets are correct. They test different things.

- **50 vs 51 and 53 vs 53 (study A)** change the loss function. Only 5 of 300 training slots carried partial credit in either arm, so this study says almost nothing about coverage-graded supervision.
- **47 → 53 (study B)** changes the targets. The same 300 candidates go from 0 to 166 partial-credit slots.
- **53 → 54** then changes which negatives are chosen. One case changed.

**Two comparisons that should not be made**

- **51 (A) with 47 (B).** Both runs are labelled "graded" in the files, but their candidates and labels differ and they share only 61 of 100 training cases.
- **54 (B) with 53 (C) on 4B.** Targets changed, but so did hardware, software and scoring setup.

**Limits of the 47 → 53 result**

- It is one seed on one model. Its p-value is .031 before any correction for the several contrasts tested.
- Coverage targets are also softer than binary ones. No control separates the coverage information from general label softening.
- Study B has no pairwise arm on the same candidates, so "coverage-graded versus conventional LoRA" is not directly measured.

Source: [supervision_reconciliation.csv](data/supervision_reconciliation.csv)

## 2. Exploratory data analysis

"Headline run" is the 0.6B coverage-graded run with verified partial negatives. It used 100 of the 300 training cases.

### 2.1 Requirement coverage
![Coverage](figures/01_candidate_coverage.png)

**Shows:** Half-matching documents are the largest group above zero coverage, at 26% of all candidates and 55% of those used in the headline run. Grey means at least one requirement is unresolved, so the bar is a lower bound on coverage.
**Decision:** Give partial matches partial credit instead of treating every nonmatch alike.

### 2.2 Candidate categories
![Categories](figures/02_candidate_categories.png)

**Shows:** The dataset has 593 full, 1,084 verified partial, 502 verified nonmatch and 722 unresolved candidates. The headline run used 101, 198, 1 and 0.
**Decision:** Exclude unresolved candidates from training. The cost is that the headline run saw almost no complete nonmatches.

### 2.3 Speakers and requirements
![Structure](figures/03_speakers_requirements.png)

**Shows:** The headline run is simpler than the full dataset. 91% of its conversations have three speakers and 81% have two requirements, against 65% and 58% overall.
**Decision:** Report results by requirement count, and stratify the next training sample by it.

### 2.4 Token lengths
![Token lengths](figures/04_token_lengths.png)

**Shows:** Conversations are short (median 53 tokens). 336 of 437 training documents exceed the 512-token limit. Only 4 of 2,080 selected passages do before the prompt is added.
**Decision:** Select passages before reranking instead of cutting off whole documents. Conversation length is not a constraint.

### 2.5 Domains
![Domains](figures/05_domains.png)

**Shows:** SciPy is 25% of the dataset and 36% of the headline run. The vector-search domain has 22 cases and none were used.
**Decision:** Balance domains in the next training sample, and resample by family when computing intervals.

### 2.6 Label uncertainty
![Labels](figures/06_label_uncertainty.png)

**Shows:** 1,661 of 7,299 requirement labels (23%) are unknown, across candidates in 133 cases. In the headline run it is 5 of 663.
**Decision:** Keep "unknown" separate from "contradicted", and spend review time on those cells first.

### 2.7 Duplicates and train/evaluation overlap

| Check | Result |
|---|---|
| Repeated training conversations | 0 of 300 |
| Development conversations identical to training | 0 of 127 |
| Development documents identical to training | 0 of 69 |
| Near-duplicate pairs among training documents | 5 |
| Distinct candidate pools | 49 for 300 cases |
| **Development documents nearly identical to a training document** | **2: AdaBoostClassifier (94% of its text) and AdaBoostRegressor (100%)** |

**Shows:** An exact-match check misses two documents that come from another scikit-learn version. They were used in 2 groups of the requirement-balanced run and in **no headline training group**, so the 54/71 result is unaffected. AdaBoostClassifier is the correct answer for two legacy cases, within-ml-01 and within-ml-02.
**Decision:** Check near-duplicates, not only exact matches, before training. Treat 300 cases as fewer independent examples, because candidate pools repeat.

Sources: [eda_quality.json](data/eda_quality.json), [overlap](data/eda_train_development_document_overlap.csv), and the other `eda_*` files in [data](data/).

## 3. Requirement-sensitive evaluation

### Full@1 by number of requirements, open retrieval

| Method | 2 requirements, n = 78 | 3 requirements, n = 23 |
|---|---:|---:|
| BM25 | 23 (29%) | 0 (0%) |
| Qwen Embedding | 30 (38%) | 1 (4%) |
| RRF | 35 (45%) | 3 (13%) |
| RRF + BGE | 26 (33%) | 7 (30%) |
| RRF + pretrained Qwen 0.6B | 36 (46%) | 9 (39%) |
| RRF + coverage-graded Qwen 0.6B | 37 (47%) | 7 (30%) |
| RRF + pretrained Qwen 4B | 43 (55%) | 14 (61%) |
| RRF + ordinary LoRA Qwen 4B | 44 (56%) | 15 (65%) |

![By requirement count](figures/09_by_requirement_count.png)

First-stage retrieval drops sharply at three requirements, while 4B does not. Hit@20 for RRF is 70/78 and 21/23, so the right document is usually retrieved and reranking matters most. The three-requirement group is small and comes from different families, so requirement count may not be the only cause.

### Coverage and full-above-partial, fixed pools

These need requirement labels, which exist for 57 pools (56 answerable). Only 18 cases, with 61 document pairs, contain a verified partial match. This is too few to separate the methods.

| Method, study B | Full above every verified partial, cases | Pairs | Coverage@1, unknown counted as unmet | Unknown counted as met |
|---|---:|---:|---:|---:|
| Pretrained 0.6B | 17/18 | 55/61 | .929 | .991 |
| Binary targets 0.6B | 15/18 | 54/61 | .908 | .979 |
| Coverage-graded, hard negatives 0.6B | 18/18 | 56/61 | .938 | 1.000 |
| Coverage-graded, partial negatives 0.6B, seeds 42, 7, 13 | 18, 16, 16 of 18 | 56, 55, 55 of 61 | .938, .938, .932 | 1.000, 1.000, .994 |
| Pretrained 4B | 17/18 | 53/61 | .955 | 1.000 |
| Ordinary LoRA 4B, seed 42 | 18/18 | 54/61 | .955 | 1.000 |

The two Coverage@1 columns are bounds. Coverage@1 is **not available for open retrieval**, because most retrieved documents have no requirement labels.

### No-answer cases, threshold of zero

| Model | Fixed pool | Compatibility probe | Open retrieval |
|---|---:|---:|---:|
| Pretrained Qwen 0.6B, wrongly accepted | 5/6 | 9/10 | 3/3 |
| Pretrained Qwen 4B, wrongly accepted | 6/6 | 10/10 | 3/3 |

The score ranks documents but does not work as an accept/reject decision. The samples are too small to set a threshold.

Sources: [open_by_requirement_count.csv](data/open_by_requirement_count.csv), [requirement_metrics_judged_pools.csv](data/requirement_metrics_judged_pools.csv), [no_answer.csv](data/no_answer.csv)

## 4. Error analysis

Pretrained 4B on the 101 answerable open cases. Each case appears once.

| Outcome | Cases | Example | Fix to test |
|---|---:|---|---|
| Known reference first | 57 | within-ml-06 | |
| Valid alternative first | 26 | | Add checked alternatives to the references |
| Known reference not retrieved, no valid alternative first | 8 | 14aff233cfdc: ReplicationController page first | Improve first-stage retrieval |
| Verified partial above the full match | 5 | within-ml-04: RandomForestClassifier above HistGradientBoostingClassifier (rank 3) | Check each requirement separately |
| Unresolved document above the full match | 3 | python-dataclass: "What's New in 3.7" first | Human review |
| Incompatible document above the full match | 2 | ttl-read: PEXPIRETIME (expiry timestamp) above PTTL (remaining time) | Near-miss negatives on operation meaning |

![Error partition](figures/10_error_partition.png)

- **Known-reference scoring understates the system.** 26 of its 44 apparent failures put a provisionally valid alternative first.
- **Retrieval is the largest single confirmed failure.** The reference is missing from the top 20 in 10 cases, 2 of which still had a valid alternative first. Reranking cannot recover a missing document.
- **Relevance is sometimes mistaken for satisfaction.** Seven cases rank a verified partial or incompatible document above the full match. The documents are on topic but miss a requirement. This cause is our reading of the examples, not a measured mechanism.
- **Evidence is often not shown to the model.** For 43 of 104 requirement–evidence pairs, less than 20% of the evidence text is in the passage. Only 3 of the 52 reference inputs were cut at 512 tokens, so passage selection is the main cause. References with such a gap were ranked first in 19 of 29 cases, against 15 of 23 without, so no effect on ranking is shown. This is a text-overlap measure and can miss paraphrased evidence.

**Needs human adjudication:** the 26 valid-alternative verdicts, the 7 partial or incompatible verdicts and the 3 unresolved cases, all for 4B. Comparing first-stage methods fairly also needs their 46 to 65 unresolved first documents judged.

Sources: [error_cases.csv](data/error_cases.csv) lists every case and document, [error_partition.csv](data/error_partition.csv), [evidence_visibility_summary.json](data/evidence_visibility_summary.json)

## 5. Worked example: `within-ml-06`

This is an archived development case. The conversation was constructed for the project and the speakers are not real people.

> **Noa:** We need a documented scikit-learn estimator for a new tabular prediction workflow.
> **Amir:** We need this capability. Predict discrete labels with a classifier.
> **Dana:** Please include this. Specify categorical input features.
> **Maya:** We need this capability. Permit user-specified weights for classes.

**Preprocessing.** Speaker names and filler phrases are removed: *"We need a documented scikit-learn estimator for a new tabular prediction workflow. Predict discrete labels with a classifier. Specify categorical input features. Permit user-specified weights for classes."*

**Retrieval and reranking.** The full match is `HistGradientBoostingClassifier`.

![Worked example](figures/11_worked_example.png)

| Document | BM25 | Dense | RRF | 0.6B score (rank) | 4B score (rank) | Classifier | Categorical features | Class weights |
|---|---:|---:|---:|---:|---:|---|---|---|
| **HistGradientBoostingClassifier** | 24 | 13 | 13 | 5.81 (1) | 2.50 (1) | Supported | Supported | Supported |
| LogisticRegression | 11 | 5 | 1 | 4.94 (2) | 2.13 (2) | Not judged | Not judged | Not judged |
| GradientBoostingClassifier | 30 | 4 | 5 | 3.19 (3) | 1.88 (3) | Not judged | Not judged | Not judged |
| getting_started | 2 | 24 | 3 | 2.44 (4) | 1.38 (4) | Not judged | Not judged | Not judged |
| AdaBoostClassifier | 22 | 6 | 4 | 1.50 (5) | −0.63 (7) | Supported | Unknown | Unknown |

Scores are yes/no margins from the pretrained rerankers. Compare them within a model, not between models.

**Evidence in the source documentation**

| Requirement | Text |
|---|---|
| Classifier | "Histogram-based Gradient Boosting Classification Tree." |
| Categorical features | `categorical_features : array-like` |
| Class weights | `class_weight : dict or 'balanced'` |

**What to say about it.** BM25 ranks FAQ and getting-started pages highly and puts the full match at 24, outside its own top 20. Fusion brings it into the pool at 13, and the reranker moves it to 1. Pretrained and fine-tuned models all rank it first, so this shows the value of reranking, not of fine-tuning. The passage given to the reranker does not include the `class_weight` line, so the model did not see evidence for every requirement.

**Contrast case.** `within-ml-04` replaces class weights with native missing-value support. The same full match is at RRF rank 3, but 4B keeps it at 3 and puts RandomForestClassifier, a verified partial match, first.

Sources: [full example](data/example_within-ml-06.json), [all 20 candidates](data/example_within-ml-06_candidates.csv)

## 6. Missing evidence

1. Independent human judgments. There are none, so every alternative and partial verdict is provisional.
2. A conventional pairwise arm on study B's candidates, and a label-smoothing control.
3. More seeds for the binary-target control behind 47 → 53.
4. A controlled 4B comparison of binary and coverage-graded targets.
5. Requirement labels for open-retrieval documents, needed for open Coverage@1.
6. A no-answer set large enough to set and test a threshold.
7. Labels for requirement misunderstanding. No text was lost in 104 of 104 preprocessed conversations, but whether meaning was misread was never annotated.

The independent final test remains sealed and is not part of this list.

## 7. Reproducing the numbers

Model scores come from the committed experiment files. The git-ignored documents were rebuilt from public sources. The rebuilt corpus and both evaluation plans match their archived SHA-256 hashes, so evaluation inputs are identical.

Ten documents in the rebuilt training files contain a Python memory address from a function signature. It changes on each rebuild and shifts a few lengths by one or two tokens. No reported figure changes. These addresses should be stripped before the next training run.

```
python -m scripts.rebuild_public_data <download folder>      # in a separate clone, see the script header
python -m scripts.midterm_evidence --tokenizer <download folder>/tokenizer.json
python -m scripts.midterm_figures
```
