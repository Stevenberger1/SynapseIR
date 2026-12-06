# SynapseIR research optimization milestone

This study tests changes to candidate generation and supervision before larger training. The original 50 technical cases remain provisional and separate from the new diagnostics. All external reserved benchmark queries stayed outside training.

## Training data and source reliability

The 122-case cohort has 48 requirement labels, 53 candidate documents and seven recorded document families. It contains only **six distinct candidate pools**, with the largest reused for 35 conversations. Counting templates or paraphrases as new supervision would mask this degree of dependence. Source-backed API profiling admitted 13 of 175 combinations across three additional families, bringing the provisional cohort to 135 scenarios and 76 possible candidate documents. The low yield reflects the requirement for a full match and at least two distinct partial failure patterns. We kept incompatible output-buffer and dtype settings in separate scopes. The underlying question is still how much generalization improves when the number of independently judged document families increases. [Diversity audit](../experiments/optimization/data_audit.json) · [Expansion manifest](../experiments/optimization/expansion.json)

| Source | What was checked | Use in this study |
|---|---|---|
| Dev Knowledge Base | Pinned 426,107 training and 1,000 upstream test rows, URL and chunk fields, MIT metadata and underlying documentation provenance | Technical retrieval corpus. Official documentation licenses still apply. |
| FreshStack | All five published query configurations exposed a test split. Queries include nugget judgments. Release metadata specifies CC BY-SA 4.0. | Borrow scoring and collection methodology. Reserve the benchmark. |
| MultiConIR v2 | Pinned corpus, query and qrel schemas from five domains. Dataset card lacks a clear license field. | Use the one-constraint modification idea on original probes. Preserve external examples. |
| QUEST | Inspected eight records from the named training split. Public schema includes query, original query, target documents and metadata. Apache-2.0 statement names code and models. | Study conjunction and exclusion design. Confirm data terms before ingest. |
| ProCIS | Official train, dev, future-dev and test archives with Reddit prefixes and Wikipedia judgments. Archive metadata identifies CC BY-NC 4.0. | Test a small Wikipedia collective challenge. Archived raw conversations stay local. |
| Public questions and discussions | Stack Overflow contribution licenses depend on the revision. GitHub public visibility permits platform functions and leaves separate reuse terms to check. MS MARCO has noncommercial research terms. | Two original Stack Overflow task paraphrases with attribution and executable NumPy checks. No bulk ingestion. |

The CoDeR paper motivates separating ordinary topical retrieval from compatibility when constraint polarity changes. The existing corpus is large enough to prototype retrieval across complete parent coverage. The immediate data acquisition problem is finding source-verifiable supervision within it. [Source audit and schemas](../experiments/optimization/sources.json) · [CoDeR](https://arxiv.org/abs/2606.13204) · [Stack Overflow licensing](https://stackoverflow.com/help/licensing)

The previous NLI screen agreed on 54/100 labels. Separately, the earlier Qwen mining run ranks **104 provisional nonmatches above every known positive**, covering 60 scenarios and 28 documents. Of those 104, 103 contain an unknown requirement cell and only one has an explicit contradiction. High scores can indicate a hard near miss, absent passage evidence or an overlooked valid candidate. Treating this whole pool as verified negatives risks training against real solutions. The prioritized packet takes distinct high-scoring document–requirement cells for blinded source review. [Negative risk audit](../experiments/optimization/negative_risk.json) · [Prioritized review packet](../data/optimization/blind_high_score_nonmatches.json)

A binary document-grounded screen with the specialized 4B reranker accepted 10/11 selected source-supported cells and rejected the selected explicit contradiction. Of 12 source-unknown cells that NLI called supported, the reranker accepted two. These are deliberately small, targeted samples. The result helps prioritize source checks and leaves disputed labels unresolved. A binary reranker cannot distinguish contradictions from missing evidence by its score alone. [24 screened cells](../experiments/optimization/annotation-4b.json)

## Independent retrieval

The dense indexes include every distinct parent URL in the 52,245-section supplemented corpus. Each parent contributes a lead view and, where available, a second query-independent view built from dispersed excerpts. This yields **6,223 vectors over 3,250 parents** per encoder. BM25 ranks all sections and takes the best section score under each parent. Dense retrieval performs exact cosine scoring of every stored view, takes the maximum by parent and forms reciprocal-rank hybrids with BM25. Embeddings are not conditioned on the lexical shortlist. Version aliases, exact references and unjudged pages remain separate. Exhaustive dense embedding at section-level granularity remains unmeasured.

| Retrieval over all parents | Exact Hit@10 | @20 | @50 | @100 |
|---|---:|---:|---:|---:|
| BM25, consolidated | 21 | 28 | 41 | 48 |
| BGE, independent | 4 | 7 | 25 | 38 |
| BGE + BM25 | 10 | 19 | 45 | 49 |
| Qwen embeddings, independent | 14 | 17 | 30 | 39 |
| Qwen embeddings + BM25 | 22 | 36 | 43 | 49 |
| BGE plus per-request fusion | 4 | 4 | 19 | 36 |
| Qwen embeddings plus per-request fusion | 7 | 13 | 24 | 35 |

The Qwen hybrid has the strongest measured exact coverage at depth 20. Standalone BM25 remains stronger than either standalone dense encoder at depth ten. With this index, broadening the candidate depth from ten to twenty improves opportunity for reranking more than splitting turns into subqueries. Pretrained Qwen reranking the hybrid top ten moves an exact known positive to first in **12/50** cases, with only 22 pools containing one in the first place. Unjudged open results prevent a precision claim. The earlier shortlist-fed system reached 13/50 exact rank one. A genuine independent candidate generator improves coverage at some depths while the top-ten open result remains similar. [Queries and exact parent rankings](../experiments/optimization/analysis.json) · [Open reranker predictions](../experiments/optimization/open-rerank-qwen-embedding-hybrid-10.json) · [Blind open judgment pool](../data/optimization/blind_open_pool.json)

## Pretrained rankers and inference

The specialized **Qwen3-Reranker-4B** reaches **49/50**, versus 45/50 for 0.6B on the same fixed pools, passages and consolidated queries. It recovers five of the compact model's failures and introduces one, on ordered scaling with rollout. The 95% topic-group bootstrap interval for the gain is about −4.8 to +26.8 percentage points. nDCG@10 rises from .964 to .990. The 4B comparison ran in two 25-case shards with a combined runtime of 95 seconds including two loads and a peak of 7.71 GiB allocated on the RTX 3080. This is the compact model's most useful new teacher candidate, with reliability still limited by the correlated developmental labels. [First specialized-model shard](../experiments/optimization/specialized-4b-a.json) · [Second shard](../experiments/optimization/specialized-4b-b.json) · [Specialized model card](https://huggingface.co/Qwen/Qwen3-Reranker-4B)

On the same 12-case noise slice the 4B model reaches **12/12** and 0.6B reaches **10/12**. On held-out SQLite the 4B model gets **7/7** answerable cases at rank one versus **6/7** for 0.6B, including the version-sensitive case. It accepts the impossible SQLite query at zero, which the compact model rejects. The teacher gate required matching or improving both rank one and no-answer rejection on that challenge. The 4B model failed the rejection check, so no student was trained on its logits. The implementation supports a screened experiment in which candidate IDs and query hashes agree and the teacher ranks known positives ahead of every negative. [Noise slice](../experiments/optimization/noise-specialized.json) · [Specialized challenge scores](../experiments/optimization/specialized-challenge.json) · [Teacher gate](../experiments/optimization/teacher_gate.json)

With the compact model, the stricter version and configuration instruction produces 39/50. Requirement-wise mean, minimum and soft minimum produce 39/50, 35/50 and 38/50 respectively. The minimum greatly reduces false accepts at zero after known positives are withheld, with a cost to rank-one recommendation. These are sensitivity diagnostics. They provide no reason to replace the short consolidated reference with decomposition or a stricter ranking prompt on the current data. [Instruction predictions](../experiments/optimization/scoped-06.json) · [Aggregation predictions](../experiments/optimization/aggregate-06.json)

## Supervision objectives

Each loss sees the same 36 stratified groups. A group holds one or two known positives and two negatives selected at different lexical difficulty ranks. Training uses the same seed, LR 0.00003, LoRA rank 8, passages and query presentation. The listwise loss assigns equal mass to all included positives. The graded loss assigns partial target mass proportional to supported requirements and gives contradicted candidates zero mass. This is a small common-input comparison inspired by the official Qwen pointwise and listwise recipes. The absolute classification term changes the score scale. [Official Qwen training guide](https://github.com/QwenLM/Qwen3-Embedding/blob/main/docs/training/SWIFT.md)

| Objective | Full@1 on the 50 cases | Correct paired reversals /29 | False accepts after withholding positives at zero /50 |
|---|---:|---:|---:|
| Pretrained baseline | 45 | 14 | 42 |
| Pairwise | 44 | 15 | 42 |
| Pointwise | 42 | 13 | 5 |
| Multi-positive listwise | 45 | 15 | 42 |
| Pairwise and classification | 42 | 14 | 11 |
| Graded listwise, initial seed | 46 | 17 | 48 |

Graded listwise initially recovers one rank-one case while worsening rejection at zero. Pointwise lowers zero-threshold false acceptance while losing three rank-one cases and reducing correct full-pool accepts from 45 to 21. Topic-held-out calibration raises those correct pointwise accepts to 35 with 16 false accepts. The pretrained reference obtains 40 and 13. Separate calibration and ranking are essential. These topic folds are derived from the same provisional development regime. [Paired results, scores and calibration](../experiments/optimization/analysis.json)

Graded rank one replicates at **46/50, 47/50 and 46/50** across seeds 42, 7 and 13. The prior source-backed StatefulSet scope correction raises the pretrained compact reference to **46/50** and leaves these three scores unchanged. On the corrected labels the incremental gain shrinks to one case in one seed. The 4B result remains **49/50** under the same correction. At topic-held-out thresholds, all three graded seeds still false-accept 13 negative-only pools, equal to the pretrained count. [Scope-corrected and threshold results](../experiments/optimization/analysis.json)

The listwise arms consume 120 candidate exposures per epoch. Rates of 0.00001, 0.00003 and 0.0001 score **44/50**, **45/50** and **44/50** after one epoch. With 0.00003 across three checkpoints, the training loss declines from .813 to .656 to .534, while rank-one accuracy changes from **45/50 to 43/50 to 44/50**. Early checkpoint selection matters on this small corpus. Lower training loss supplies no evidence that these adapters need additional exposure on the same 36 groups. [Checkpoint series](../experiments/optimization/exposure-3.json) · [Low rate](../experiments/optimization/lr-low.json) · [High rate](../experiments/optimization/lr-high.json)

The listwise run on the expanded 135-case source pool also reaches **45/50** with 36 updates and 120 candidate exposures. Only two selected groups come from the newly added families in this draw. This is a small fixed-budget check and an insufficient intervention for estimating the value of a genuinely broader training distribution. [Expanded-pool realized schedule](../experiments/optimization/diverse-list.json)

## Counterfactual and other generation diagnostics

Exactly one requirement phrase changes in each eligible flip. The document candidates and other turns stay fixed, and the provisional positive set reverses. The builder finds 72 eligible training pairs of scenarios and 29 development pairs. Four training pairs involve explicit contradictions. Most flips instead distinguish supported from insufficient evidence, and many reuse the same articles. The development document families are absent from training.

The matched training comparison uses the same cases and selected documents, including a known reversed document, in both arms. The control uses the original wording of both source scenarios. The intervention edits one requirement in place. Edited wording reaches 45/50 versus 44/50 for the control on ordinary development. Both correctly reverse 15/29 paired rankings. This tests incremental value over a control that already has reversal-aware negatives. It is not a comparison to no counterfactual supervision of any kind. [Counterfactual cases](../data/optimization/counterfactuals.json) · [Matched control](../experiments/optimization/flip-control.json) · [Edited-input training](../experiments/optimization/flip-training.json)

Positive-document-first cases carry the historical broader positive sets with more repeated training documents. Candidate-set-first profiling adds three isolated API families. The question-first prototypes use two public NumPy tasks paraphrased into group dialogue, and verify concrete behavior with NumPy. Three artificial controls isolate an axis change and a paraphrase of the same requirement. Those probes remain separate from the retrieval index and training. Since they use the same subject family as the new annotation survey, they provide a shortcut check rather than an independent benchmark. [Question and artificial-document prototypes](../data/optimization/generation_probes.json)

The compact reranker gets six of seven answerable SQLite questions correct and rejects the impossible single-scalar query at zero. Its miss on a SQLite 3.40 query favors a function reporting type rather than returning the scalar value on the specified version. It solves all six answerable Wikipedia variations, including the paired requirement changes, and incorrectly accepts a source when the one-winner and multi-seat constraints are combined. It gets one of two question-first NumPy prototypes and all three artificial controls. This gap makes the artificial examples useful for checking mechanisms and poor standalone evidence of transfer. [Challenge predictions](../experiments/optimization/provisional-challenge.json)

## Embedding adaptation

Two compact BGE LoRA adapters use 36 explicit contrastive pairs derived from the same scenario and positive schedule. One uses lexical negatives and the original dialogue. The other uses minimal requirement edits and the reversing documents. The loss uses exactly one negative per example and never treats other examples' positives as negatives. The comparison changes the negative-selection policy and the wording together. Both adapters re-embed the complete 3,250-parent index.

Standalone BGE remains at **4/50 exact Hit@10 and 7/50 at 20** with either adapter. Lexical-supervised BGE matches pretrained BGE at 38/50 at depth 100, and flip-supervised BGE reaches 37/50. In lexical fusion, the lexical adapter gains one hit at depth 20 and ties at depths 10, 50 and 100. The counterfactual adapter ties the original fusion at each of those depths. These results do not motivate scaling either exact training recipe. [Lexical adaptation](../experiments/optimization/bge-adapt-lexical.json) · [Counterfactual adaptation](../experiments/optimization/bge-adapt-flip.json)

## Ranked research priorities

1. **Adjudicate difficult documents and open retrieval results.** Reused pools and missing evidence are the biggest barriers to interpreting both training and end-to-end quality.
2. **Expand independent document families.** The API profiles increase breadth, but the fixed-budget experiment barely increases exposure to the new families. Task-first requests and verified requirement reversals are stronger data investments than more paraphrases of the same documents.
3. **Carry forward the observed model gains.** The specialized 4B ranker and independent Qwen embedding fusion merit broader development evaluation. Runtime and GPU memory make the compact ranker an important reference.
4. **Prioritize graded and multi-positive listwise supervision.** Graded training is the strongest rank-one candidate here. Ordinary listwise is a useful multi-positive reference. Threshold calibration and scope-specific compatibility remain distinct tasks.
5. **Increase new supervision before increasing exposures.** The three-epoch run learns its training groups more closely while development declines relative to epoch one.
6. **Revisit balanced negatives after adjudication.** Earlier matched exposure differences were small, and almost every newly flagged high-ranked nonmatch contains an unknown cell. Requirement balancing still needs a study with richer independently failing negatives.
7. **Deprioritize weak configurations.** Avoid repeating the present BGE adaptation recipes, the current per-request fusion, or more learning-rate sweeps on the same 36 groups. Artificial modifications remain useful as controls for shortcut behavior.
8. **Run the next larger comparison on a frozen development protocol.** Independently adjudicate cross-family candidates, include realistic revisions and no-answer requests, then compare compact pretrained, graded and specialized rerankers over identical independently retrieved pools. Evaluate ranking, version compatibility and abstention separately. Reserve the final test for subsequent work.

The research scope remains provisional. Independent adjudication, focused passage selection on unfamiliar document families, and stronger generative requirement extraction remain open. The current experiments retain the deterministic consolidation reference, and they do not support a production confidence threshold.

All eight index files and 17 adapter checkpoints were transferred to the PC and hash-verified. The temporary RTX 3080 worker directory was removed after verification. The public snapshot contains code, derived results and review packets. Raw indexes and weights live in the local data/raw directory. [Index checksums](../experiments/optimization/index_digests.json) · [Reproduction commands](../README.md#reproduce-the-optimization-experiments)
