# SynapseIR accuracy research milestone

Full-section retrieval produced the clearest improvement. Across the same 50 provisional technical cases, Qwen section retrieval fused with BM25 surfaced a known satisfying document in **41/50** top-20 pools, up from **36/50** with parent views. The specialized Qwen3-Reranker-4B successfully trained and reloaded in BF16 on one 10 GiB RTX 3080. The bounded comparisons have yet to establish an accuracy gain from reranker fine-tuning.

## Data and supervision

The technical cohort grew from **135 to 167 scenarios**, **76 to 161 labeled candidates**, and **9 to 20 distinct pools**. Scikit-learn contributed 24 training cases across seven new API families. SciPy and NumPy contributed eight across four more families. Candidate-set-first generation gave the strongest supervision evidence in this milestone. The builders required at least one jointly satisfying candidate and two partial patterns that each fail a different requirement. Pinned signatures and default API capabilities determined the labels. The model saw official API text, while the output manifests distinguish executable annotations from source passages. This is evidence of an explicit API interface at that version. Behavioral or configuration claims beyond that interface require separate checks. The training schedules generally present one or two positives and two negatives per update. The 300–500 scenario and 200–400 document targets remain open. [Runtime judgments](../data/accuracy/runtime_label_manifest.json) · [Scikit-learn admission audit](../experiments/accuracy/technical_audit.json) · [Numerical admission audit](../experiments/accuracy/numerical_expansion.json)

The 240 earlier scenario proposals yielded 30 grouped shortlists for source verification. Document-first generation supplies useful positive coverage but often reuses candidates. Candidate-set-first makes the negative failure modes explicit but still relies on templated dialogue for most training cases. Real-question-first work used earlier NumPy question paraphrases and related public pandas discussions to identify realistic pitfalls. The pandas challenge uses original dialogue and executable pandas 3.0.3 checks. Public question text was excluded from training. Counterfactual examples prioritize the previously verified explicit contradictions and reuse the candidate set. Earlier artificial-document controls are useful for isolating mechanisms and have yet to show transfer to technical questions. Artificial documents were kept out of this milestone's technical training and retrieval corpus. [Proposal shortlist](../data/accuracy/prioritized_proposals.json) · [Previous generation probes](../data/optimization/generation_probes.json) · [Public as-of merge discussion](https://stackoverflow.com/questions/57919854/pandas-merge-asof-giving-duplicate-matches) · [Public concat discussion](https://stackoverflow.com/questions/49620538/what-are-the-levels-keys-and-names-arguments-for-in-pandas-concat-functio)

Two versioned source checks changed two historical judgments. Redis 7.2.0 supports repeated keys and IDs in `XREADGROUP`, yielding one previously overlooked positive pair. PostgreSQL 17 BRIN cannot directly emit ordered output, so that cell moved from unknown to contradicted. Of 104 model-mined provisional nonmatches, 103 still have at least one unknown cell after this pass. The earlier NLI and 4B screens prioritize disagreements for review. The uncertainty-aware training arms retain a common label set and assign weight .25 to uncertain candidates without explicit contradictions. The correction preview and independent review are separate from the training ablation. Verified partials occur in the graded arms, but their incremental value has no isolated run. Verified model-mined negatives and requirement balancing need more adjudicated alternatives before comparison. [Source correction preview](../experiments/accuracy/supervision_audit.json) · [Earlier independent machine screen](../experiments/optimization/annotation-4b.json) · [Blind unresolved-label packet](../data/optimization/blind_high_score_nonmatches.json)

### External dataset decisions

| Source | Observed records and decision |
|---|---|
| Dev Knowledge Base | 426,107 train and 1,000 test rows with URL, source, content and chunk ID. Supplies technical source text, with no requirement labels. The release has MIT metadata and the underlying sources have their own terms. |
| FollowIR training | Pinned release has 1,776 synthetic rows with query, instruction, document, binary label and score. The audit retained 178 same-query-and-instruction groups with a positive and a negative from six topic-track prefixes. Apache-2.0 release metadata. Useful as binary instruction-following supervision. It has no verified technical partial labels or independent requirement reversals. |
| FreshStack | The five published test configurations have 672 technical queries with nuggets and cross-document judgments. Useful for requirement coverage methodology and held-out evaluation. Published dataset terms are CC BY-SA 4.0. |
| QUEST | The official files contain 1,307 train, 323 development and 1,727 test queries, with 6,307 rows in the augmented training file. Eight train records were inspected for query, target documents and annotation metadata. Conjunction and exclusion are useful designs. The repository Apache-2.0 language names code and models, and this study did not reuse the labels. |
| MultiConIR | The paper reports 2,307 positive documents, 23,070 queries and 23,070 perturbed negatives across five domains. The hard negatives are relevant as diagnostics, and rows use query, corpus and qrel views. Upstream document licenses differ by domain and the inspected revision lacks a release license field. This study used original probes. |
| ProCIS | The release contains over 2.8 million conversations, with train, dev, future-dev and test partitions. Training and development expose Reddit posts, threads and Wiki links. Test adds human annotations. Prefixes supply multiparty context, while links supply weak ranking labels. The archive specifies CC BY-NC 4.0. The separate preparation below preserves earlier judged article groups. |
| InstructIR | MS MARCO-derived release with 9,906 test relevance rows. Instruction and alternate formulations inform prompt invariance. It was reserved, and downstream reuse would need to respect source terms as well as MIT release metadata. |
| CodeSearchNet and BRIGHT | CodeSearchNet has about 1.88M training pairs across six languages, with function text and docstrings plus held-out splits. It provides code/topic relevance with little direct conjunctive supervision. BRIGHT is a separate reasoning-intensive retrieval benchmark. Neither contributed training here. |

External training used only the allowlisted FollowIR tracks and never used external evaluation examples. The technical development URLs and candidate families were separately checked. The source-track filter excludes suspect topic prefixes without proving that all external source topics are disjoint from every prior benchmark. [Pinned FollowIR audit](../experiments/accuracy/external_audit.json) · [Earlier source audit with schemas](../experiments/optimization/sources.json) · [QUEST release files](https://github.com/google-research/language/blob/master/language/quest/README.md) · [MultiConIR paper](https://aclanthology.org/2025.findings-emnlp.726/) · [ProCIS release](https://github.com/algoprog/ProCIS) · [InstructIR release](https://huggingface.co/datasets/kaist-ai/InstructIR) · [CodeSearchNet release](https://github.com/github/CodeSearchNet) · [BRIGHT release](https://huggingface.co/datasets/xlangai/BRIGHT)

## Development protocol

The first diagnostic has seven held-out scikit-learn splitter cases and eight SQLite cases, including 13 answerable requests and two with incompatible requirements. The second has eight authored pandas cases and holds the candidate family fixed across requests. It includes an explicit revision, a pandas 3.0 anti-join, multiple valid positives, and one incompatible request. Training and challenge candidates are separate. Case selection followed source contracts and recognizable tasks. It was independent of the evaluated model rankings. Reported results use provisional labels, and the two small diagnostics provide limited estimates of generalization. The freeze validator now checks the new source manifests and reviewed conversation inputs. An independently adjudicated final test remains pending. [API review](../data/accuracy/blind_api_review.json) · [Numerical review](../data/accuracy/blind_numerical_review.json) · [Pandas review](../data/accuracy/blind_authored_review.json) · [Freeze validator](../scripts/freeze_reviewed_test.py)

## Full-section retrieval

Each independent index embeds **52,245 coherent sections from 3,250 parents**. Scores compare max section similarity with the mean of the two best sections. Hybrid uses reciprocal-rank fusion with full-index BM25. The section and prior parent runs use different representations and token budgets, 96 and 192 per view respectively. The table counts cases with any exact known positive, out of 50. [Per-run predictions and index manifests](../experiments/accuracy/) · [Original parent comparisons](../experiments/optimization/analysis.json)

| Candidate generator | @10 | @20 | @50 | @100 |
|---|---:|---:|---:|---:|
| BM25 | 21 | 28 | 41 | 48 |
| BGE parent | 4 | 7 | 25 | 38 |
| BGE section max | 17 | 23 | 39 | 47 |
| BGE section top two | 19 | 26 | 41 | 50 |
| BGE section max hybrid | 23 | 27 | 46 | 49 |
| BGE section top two hybrid | 22 | 31 | 48 | 49 |
| Qwen parent | 14 | 17 | 30 | 39 |
| Qwen parent hybrid | 22 | 36 | 43 | 49 |
| Qwen section max | 20 | 34 | 44 | 50 |
| Qwen section top two | 28 | 39 | 48 | 50 |
| Qwen section max hybrid | 30 | 40 | 48 | 49 |
| Qwen section top two hybrid | **32** | **41** | **48** | 49 |

![Known-positive retrieval hit rate by candidate depth](figures/accuracy_retrieval.png)

All 50 cases have known exact positives in the 3,250-parent corpus. Qwen standalone top-two section retrieval recovers all 50 by depth 100. Fusion misses one exact Kubernetes Deployment URL at that depth while retrieving a version alias at rank 38. At depth 20, seven of the nine exact misses have a version alias in view. This localizes part of the problem to ranking the correct source version. Candidate recall gains do not resolve whether newly surfaced sources satisfy the joint request. [Blind open packet](../data/accuracy/blind_open_review.json) · [Priority review of first recommendations](../data/accuracy/blind_open_priority.json)

Both pretrained rerankers saw the same ten candidates from the Qwen **max-section hybrid** for each of 16 cases. The subset contains six scikit-learn cases within the existing topic domain and ten unseen Kubernetes cases. Only eight pools contain an exact known positive.

| Open reranker | Known Full@1 | Known Hit@5 | Candidate Hit@10 | Known Full@1 within scikit-learn | Known Full@1 unseen Kubernetes | Unjudged first |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 0.6B | 1/16 | 6/16 | 8/16 | 1/6 | 0/10 | 12/16 |
| Qwen 4B | 3/16 | 8/16 | 8/16 | 0/6 | 3/10 | 9/16 |

These are exact known-hit counts. Version aliases need version-specific review, and unjudged hits might be valid recommendations. The end-to-end sample leaves actual open recommendation accuracy, coverage and contradictions undetermined. The earlier parent-hybrid experiment used all 50 cases, so its rank-one total cannot establish an end-to-end gain against this subset. [Compact predictions](../experiments/accuracy/open-compact.json) · [4B predictions](../experiments/accuracy/open-specialized.json)

## Reranker learning

The RTX 3080 BF16 smoke run used three updates, rank-8 LoRA on query and value projections, 512 input tokens and learning rate 0.00003. The maximum recorded pre-clip gradient norm was **6.69** and the run reloaded its saved adapter and verified the monitor scores. Peak PyTorch allocation was **7,978 MiB**. One-document-at-a-time gradient recomputation and gradient checkpointing bounded activation memory while preserving the listwise loss across each group. BF16 fits on the available card, so the comparative runs used it throughout. [4B smoke test](../experiments/accuracy/smoke-4b-bf16.json)

The primary compact and 4B arms share the same evaluation candidate IDs, model prompt, passages, update count and seed. Each trained arm sees 16 groups and 54 candidates in one epoch. Conventional training uses the lexical hard negative and a binary pairwise objective. Graded training preferentially includes a partial match and scores it by coverage. One of 16 groups uses different negatives between the conventional and graded arms. Graded and uncertainty-aware graded use the same candidate schedule.

| Method | Compact Full@1 | 4B Full@1 | Compact nDCG@10 | 4B nDCG@10 | Compact partial pair accuracy | 4B partial pair accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained | 13/13 | 13/13 | .981 | .967 | .944 | .778 |
| Conventional hard negatives | 13/13 | 13/13 | .982 | .967 | .944 | .778 |
| Graded listwise | 13/13 | 13/13 | .980 | .967 | .917 | .778 |
| Graded with downweighted uncertainty | 13/13 | 13/13 | .979 | .967 | .917 | .778 |

All four methods reach Hit@5 of 13/13, including 6/6 scikit-learn and 7/7 SQLite at rank one. On the seven scikit-learn cases with requirement judgments, each has average top-document coverage .857 and one first recommendation with a contradiction. SQLite only has joint labels. At the uncalibrated zero logit-gap threshold, the compact arms falsely accept one of the two natural no-answer requests and the 4B arms accept both. These rates are diagnostics under a common threshold. Both pretrained models and their loaded graded adapters reach **7/7** on the separate pandas ranking challenge. Each accepts its incompatible request. No training method improves rank one or no-answer rejection across these matched primary tests. [Fixed-pool comparison](../experiments/accuracy/summary.json) · [Pandas challenge](../data/accuracy/authored_challenge.json)

### Data source, reversals and exposure

| Compact graded schedule | Update groups | Candidate exposures | Reversed queries | Full@1 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Previous technical data | 16 | 51 | 0 | 13/13 | .981 |
| Expanded technical data | 16 | 54 | 0 | 13/13 | .980 |
| FollowIR only | 16 | 32 | 0 | 13/13 | .982 |
| Technical and FollowIR | 16 | 43 | 0 | 13/13 | .979 |
| Ordinary reversal-study control | 16 | 48 | 0 | 13/13 | .981 |
| Verified and provisional reversals | 16 | 48 | 16 | 13/13 | .981 |
| Mixed ordinary and reversal | 16 | 48 | 8 | 13/13 | .981 |
| Nested 100-case source cohort | 16 | 53 | 0 | 13/13 | .975 |
| Expanded technical data, seed 7 | 16 | 54 | 0 | 13/13 | .975 |

The source comparison matches optimizer updates. External groups contain one positive and one negative, so exposure counts differ across sources. On the original 50 development cases, the pretrained compact model and all three saved adapters trained on expanded technical, FollowIR, or mixed supervision reach **46/50 Full@1** and **50/50 Hit@5**. Each gets 12/12 within scikit-learn and 34/38 on unseen Kubernetes. The tested external data provides no rank-one gain under this budget. [Original 50-case predictions in the legacy runs](../experiments/accuracy/)

The 100-case and 159-case source cohorts are nested, and the fixed-budget draw varies the available diversity. The largest realized comparison used 24 distinct update groups from 167 available cases. The 200-, 300- and 500-case comparisons require more data.

The compact ordinary, reversal and mixed arms share the source cases, 48 candidate exposures, loss and seed. The intervention changes the requirement wording and deliberately includes the reversing candidate. Their rank-one scores and successful paired reversals are identical. The primary challenge has one scored pair with disjoint correct document sets, on SQLite. All three arms also select the expected splitter when the dialogue restates the same time-gap requirement. A separate 4B ordinary-versus-reversal pair uses eight groups and 24 exposures per arm on the pandas evaluation. Both reach 7/7, correctly switch between an as-of lookup and an ordered forward-fill merge, retain the correct API when its as-of direction changes, and accept the incompatible request. There is no observed gain in requirement reasoning from those bounded reversal runs.

The two-epoch compact graded run uses 24 groups, including 12 newly added API cases, with 81 exposures per epoch. Mean loss falls from **1.331 to 1.148**. On the pandas challenge, nDCG@10 changes from **.989 to 1.000**, correcting the placement of a second valid candidate. Full@1 stays **7/7** and the impossible case is still accepted. This isolated secondary-metric gain needs a seed repeat under matched exposure before selecting a methodology. [Run configurations, checkpoints and predictions](../experiments/accuracy/numerical-extended.json)

![Dev rank-one results and compact graded training loss by epoch](figures/accuracy_learning.png)

## ProCIS and next experiment

The separate ProCIS pool is ready for review. From 408 weak training prefixes, the builder produced 180 original prefix slots with distinct parent posts, covering 188 positive articles, while excluding 215 article titles seen in the earlier judged pools. The historical collective challenge was saturated. No new ProCIS adapter was trained. A useful comparison first needs independent judgments for competing articles and cases with incompatible requirements or no satisfying article. [ProCIS pool audit](../experiments/accuracy/procis_broader_pool.json)

Prioritize blind adjudication of the new open recommendations and the unresolved model-mined negatives. Human reviewers need to judge joint satisfaction, version compatibility, and whether a case truly has no valid result. Freeze a separate final set before subsequent tuning. The next bounded experiment should compare a Qwen section hybrid at depth 20 with the matched depth-ten reference on independent technical families. Check exact source success and adjudicated recommendation quality, then compare graded and uncertainty-aware training at matched exposure counts. Continue version-aware ranking and independently failing candidate requirements. Use paired reversals for verified label checks and expand them before drawing a learning conclusion. Secondary 4B-to-compact distillation remains deferred pending stronger teacher evidence on open recommendations and no-answer cases.

All 16 section index shards and 19 adapter checkpoints were copied to the PC and verified by SHA-256 before the temporary GPU worker directory was removed. The full section vectors, weights and downloaded training material are stored in the local `data/raw/` directory. The research snapshot contains implementation, provenance, predictions, figures and blind review packets. [Reproduction commands](../README.md#reproduce-the-accuracy-experiments)
