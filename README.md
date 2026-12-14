# SynapseIR

SynapseIR studies whether rankers can recommend technical documentation that meets the joint requirements of a group conversation. The completion study evaluates larger verified training schedules, source and sampling interventions, contextual evidence, open recommendation and ProCIS. [Final-stage checks](reports/final_checks.md) · [Completion results](reports/completion_milestone.md) · [Learning results](reports/learning_milestone.md) · [Accuracy results](reports/accuracy_milestone.md)

The independent validation workflow provides offline reviewer handoffs, adjudication, a source-family-disjoint test freeze and registered scoring. [Reviewer and coordinator workflow](reports/independent_validation.md) · [Consolidated comparative results](reports/comparative_validation.md)

The technical completion report covers the live comparison, supplementary blind review, validation readiness, and archived evidence. [Technical completion and run instructions](reports/technical_completion.md)

The presentation packet includes slide-by-slide speaker notes, exploratory data analysis, matched baselines, archived examples, and the course checklist. [Midterm outline](reports/midterm_outline.md) · [Final outline](reports/final_outline.md) · [Presentation evidence](reports/presentation_evidence.md) · [Course checklist](reports/presentation_course_checklist.md)

## Local storage

Keep the PC workspace as the primary copy. Experiment outputs belong in `experiments/`, reports in `reports/`, and larger local artifacts in the Git-ignored `data/raw/` directory. The complete Dev Knowledge Base snapshot is in `data/raw/devbase/` and the expanded section index is `data/raw/next_devbase_sections.jsonl`. Adapter directories are `data/raw/qwen_adapters/`, `data/raw/procis_qwen_adapters/`, `data/raw/bge_qwen_comparison/`, and `data/raw/milestone_adapters/`. For a university worker run, stage any needed inputs, then copy new results and adapters back into these local paths.

## Reproduce the completion study

Start with the saved learning and accuracy datasets on the PC. Rebuild the corrected supervision and shared candidate plans with their pinned source versions before using a single visible GPU. The completion adapters live in `data/raw/completion_adapters/`. Experiments and checkpoints use fresh tags.

```text
python -m scripts.audit_completion_labels
python -m scripts.audit_completion_sources
python -m src.completion audit
python -m scripts.prepare_completion_evaluation
python -m scripts.build_completion_diagnostics
python -m scripts.build_completion_procis
python -m scripts.build_completion_behavior
python -m scripts.build_completion_task_first
python -m scripts.build_completion_passages
python -m scripts.completion_context_visibility
python -m src.completion train --model qwen-reranker-4b --tag reproduced-all-4b --max-updates 45
python -m src.completion train --model qwen-reranker-4b --tag reproduced-all-4b --max-updates 45 --resume
python -m src.completion_eval --model qwen-reranker-4b --adapter data/raw/completion_adapters/reproduced-all-4b/50 --tag reproduced-fixed-4b
python -m scripts.summarize_completion
python -m scripts.render_completion_tables
python -m scripts.plot_completion
```

Resume uses the saved optimizer, random states and adapter. Repeat the resume command until the scheduled pass completes. For the open evaluation, use `--scope open` with `--offset` and `--limit` to bound each run. Preserve each slice's settings and use a shared candidate depth policy. The report distinguishes reference hits, source-checked alternatives and remaining independent judgments.

## Reproduce the substantial learning experiments

Start from the accuracy milestone's local source data and verified Qwen section index. Use CPython 3.11.9 for the label checks. The versioned API profiles record the versions used for each admitted family in the [expansion manifest](experiments/learning/expansion.json). The model commands use one visible GPU and fresh output tags. Checkpoints live under `data/raw/learning_adapters/`.

```text
python -m scripts.audit_learning_labels
python -m scripts.build_learning_data
python -m scripts.build_learning_development
python -m scripts.build_learning_no_answer
python -m scripts.build_learning_task_first
python -m scripts.build_learning_procis
python -m src.learning_evaluation retrieve
python -m scripts.audit_learning_open
python -m src.learning --model qwen-reranker-4b --method graded --groups 100 --tag reproduced-4b
python -m src.learning_evaluation score --model qwen-reranker-4b --adapter data/raw/learning_adapters/reproduced-4b/50 --tag reproduced-4b
python -m scripts.summarize_learning
```

Each primary source arm scores 300 passages and performs 50 optimizer updates. The schedule uses 100 technical groups, 150 FollowIR groups, or 50 technical and 75 FollowIR groups. Use `--correction-study` in both correction arms and add `--corrected` to apply the versioned labels. The no-answer arm uses `--with-no-answer`. The [blind review packets](data/learning/) remain provisional.

## Reproduce the accuracy experiments

Build the optimization prerequisites below first. The accuracy builders use scikit-learn 1.9.0, NumPy 2.4.6, SciPy 1.17.1 and pandas 3.0.3. Install Matplotlib for the plots. Use a disposable checkout for reproduction because several commands rebuild the published result filenames.

```text
python -m scripts.build_accuracy_data
python -m scripts.extend_accuracy_data
python -m scripts.build_accuracy_challenge
python -m scripts.audit_accuracy_labels
python -m scripts.prepare_accuracy_procis
```

For each encoder, run each shard from 0 through 7 on a single exposed GPU with a wall-clock limit. LoRA configurations, seeds, candidate exposures, checkpoint paths and hashes are in the [individual runs](experiments/accuracy/). Section indexes and LoRA weights are stored locally under `data/raw/accuracy_section_indexes/` and `data/raw/accuracy_adapters/`.

```text
python -m src.accuracy_sections build --model bge --shard 0
python -m src.accuracy_sections build --model qwen-embedding --shard 0
python -m src.accuracy_sections search --model bge
python -m src.accuracy_sections search --model qwen-embedding
python -m src.accuracy_train --model qwen-reranker-4b --method graded --groups 16 --tag reproduced-4b-graded
python -m src.accuracy_train --method baseline --open-pool sections-qwen-embedding-top-two-hybrid --tag open-reproduced-compact
python -m scripts.summarize_accuracy
python -m scripts.plot_accuracy
```

The plots read the published runs. The development labels remain provisional. Candidate URLs and conversations are in the [blind review packets](data/accuracy/).

## Reproduce the optimization experiments

These commands use the local scaling artifacts and reserve external benchmark partitions. Prepare the expanded profiles on Python 3.11 with NumPy 2.4.6. Use the SQLite and ProCIS references from the resulting local data. Rebuild fixed-name retrieval outputs in a disposable checkout to preserve the published predictions.

```text
python -m scripts.audit_optimization_sources
python -m scripts.build_optimization_expansion
python -m src.optimization_data
python -m src.optimization_retrieval lexical
```

Use a single visible GPU and a per-task wall-clock limit for model work. The dense commands index every parent independently of lexical ranking. Their default layout uses two bounded views where possible. Store the binary indexes under `data/raw/optimization_indexes/` and use `--read-index` to reuse them.

```text
python -m src.optimization_retrieval dense --model bge
python -m src.optimization_retrieval dense --model qwen-embedding
python -m src.optimization_retrieval rerank --pool qwen-embedding-hybrid
python -m src.optimization_rank baseline --tag reproduced-compact
python -m src.optimization_rank baseline --model qwen-reranker-4b --limit 25 --tag reproduced-4b-a
python -m src.optimization_rank baseline --model qwen-reranker-4b --offset 25 --limit 25 --tag reproduced-4b-b
python -m src.optimization_rank train --method list --tag reproduced-list
python -m src.optimization_rank train --method list --supervision flip --tag reproduced-flip
python -m src.optimization_embedding flip
python -m src.optimization_retrieval dense --model bge --adapter data/raw/optimization_adapters/bge-flip --tag adapt-flip
python -m scripts.summarize_optimization
python -m unittest discover -s tests -v
```

Use fresh tags for training repeats. The analysis command reads the committed experimental tags.

## Reproduce the scaling milestone

The [scaling report](reports/scaling_milestone.md) identifies which data and model comparisons share a candidate pool and which use the open index. Run acquisition and document preparation first. Use Python 3.11.9 with NumPy 2.4.6 for the API docstring snapshot, and PyArrow for the full Parquet pass.

```text
python -m scripts.build_scaling_dataset
python -m scripts.expand_devbase data/raw/devbase --broad
python -m scripts.acquire_scaling_sources
python -m src.scaling_retrieval lexical --supplemented
python -m scripts.prepare_scaling_review
python -m scripts.prepare_task_first_review
python -m scripts.prepare_procis_augmentation --expanded
python -m scripts.prepare_procis_learning --expanded
```

Execute model work with one visible GPU and a per-process wall-clock limit. Use fresh tags for fixed-pool training runs to preserve the committed artifacts. A complete epoch includes both negative slots and all positives and variants. An explicit step count selects a fixed exposure budget.

```text
python -m src.qwen_research train --arms Q4 --steps 42 --tag reproduced-84
python -m src.qwen_research train --arms Q5 --epochs 1 --tag reproduced-full
python -m src.qwen_research mine --dataset expanded --skip-evidence --tag reproduced-expanded
python -m src.qwen_research train --dataset expanded --mining-tag reproduced-expanded --arms Q4 --steps 84 --tag reproduced-expanded-168
python -m src.scaling_retrieval bge --supplemented
python -m src.scaling_retrieval qwen-embedding --supplemented
python -m src.scaling_retrieval rerank --supplemented --pool qwen-embedding-hybrid --tag reproduced-open-q0
python -m src.scaling_retrieval rerank --supplemented --pool qwen-embedding-hybrid --tag reproduced-open-q4 --adapter data/raw/qwen_adapters/reproduced-84/Q4
python -m src.scaling_conversation generate
python -m src.scaling_conversation rank
python -m src.procis_learning --expanded
python -m scripts.audit_scaling
python -m scripts.plot_scaling
python -m unittest discover -s tests -v
```

## Reproduce the Qwen research milestone

The commands in this section describe the historical 84-exposure study as archived in the [first public Qwen snapshot](https://github.com/Stevenberger1/SynapseIR/tree/aa19893f7eabd3f84f8cfa4b0c18f994828f947f). Use that snapshot to reproduce its training schedule. The current scheduler uses a complete epoch by default and scores each trained adapter on original and consolidated inputs.

The first data build uses the checked-in source snapshots and manifests. Pass `--acquire` to refetch the pinned Redis and PostgreSQL sources. Reviewed labels, a frozen final test, and machine-annotated development results have different status. See the [review protocol](reports/next_milestone_review_protocol.md) and [blind training packet](data/qwen_milestone/review_packet.json).

```text
python -m src.qwen_dataset
python -m scripts.procis_milestone
python -m scripts.prepare_procis_augmentation
python -m scripts.prepare_procis_learning
```

Run each model command with one visible CUDA GPU and pinned model caches. Keep a distinct `--tag` when repeating a run or changing its settings. Keep the corresponding `mining-<tag>.json` alongside any new tag used for training, or let the trainer reuse the original mined pool. Reproduce the primary study with the default seed, two examples per update and 42 updates per arm.

```text
timeout --kill-after=4s 65s python -m src.qwen_research mine
timeout --kill-after=4s 65s python -m src.qwen_research inference --presentations multiparty consolidated single_speaker
timeout --kill-after=4s 65s python -m src.qwen_research inference --presentations noisy decomposition
for arm in Q1 Q2 Q3 Q4; do
  timeout --kill-after=4s 90s python -m src.qwen_research train --arms "$arm"
done
timeout --kill-after=4s 70s python -m src.qwen_research train --arms Q1 --size 50 --tag nested-50
timeout --kill-after=4s 90s python -m src.qwen_research train --arms Q4 --seed 7 --tag seed-7 --combine
timeout --kill-after=4s 90s python -m src.qwen_research_baselines prompted
timeout --kill-after=4s 50s python -m src.qwen_research_baselines nli
timeout --kill-after=4s 80s python -m src.procis_learning
timeout --kill-after=4s 80s python -m src.encoder_learning
python -m scripts.summarize_qwen_research
python -m scripts.audit_qwen_retrieval
python -m scripts.plot_qwen_learning
python -m unittest discover -s tests -v
```

The open-index audit expects the 12,000-section input from the previous milestone. Plotting requires Matplotlib. The public release includes source snapshots with attribution, derived metrics, and predictions. Historical sample payloads from third-party benchmark audits and raw adapter files are held locally.

## Reproduce the data and evidence diagnostics

Run acquisition and lightweight checks with Python 3.11 or newer. Run the Parquet expansion and model commands on the university worker using the pinned snapshot and a single visible GPU for CUDA jobs.

```text
python -m scripts.acquire_within_domain
python -m src.within_domain
python -m src.capability_review
python -m scripts.expand_devbase <parquet-directory>
python -m scripts.next_mining
timeout --kill-after=5s 85s python -m src.context_experiment qwen
timeout --kill-after=5s 55s python -m src.context_experiment qwen-wide
timeout --kill-after=5s 30s python -m src.context_experiment encoder
timeout --kill-after=5s 33s python -m src.capability_review --independent-nli --device cuda
timeout --kill-after=5s 29s python -m src.within_domain --score-checkpoints
python -m scripts.audit_qwen_failures
python -m scripts.plot_next_training
python -m unittest discover -s tests -v
```

The blind review and final split process is in the [independent review protocol](reports/next_milestone_review_protocol.md). The proposal queue contains unassigned, unjudged candidate sets. The within-domain adapter diagnostic expects the checked weights from the first training run under `data/raw/milestone_adapters/`.

## Run the first controlled experiment

Use Python 3.11 or newer for acquisition and dataset construction. Run the Dev Knowledge Base processing and model commands on the university worker. The pinned Dev Knowledge Base Parquet files go in a worker-local directory as `train.parquet` and `test.parquet`. Their dataset revision is in [source configuration](configs/sources.json). Raw sources and adapter weights live under `data/raw/`.

```text
python -m scripts.acquire_workloads
python -m src.milestone
python -m scripts.extract_devbase <parquet-directory>
python -m scripts.milestone_retrieval
python -m scripts.multiconir_sample
python -m scripts.sampling_simulation
python -m scripts.procis_milestone
python -m scripts.prepare_procis_augmentation
```

Use the previously verified CUDA container or [GPU dependency pins](requirements-gpu.txt). Expose a single GPU and cache the pinned models on worker storage. The time limits below are Linux worker commands after putting the repository in the working directory. The ProCIS, Dev Knowledge Base and NLI steps are CPU jobs.

```text
timeout --kill-after=5s 36s python -m src.milestone_models bge
timeout --kill-after=5s 36s python -m src.milestone_models qwen-reranker
timeout --kill-after=5s 100s python -m src.milestone_models deberta --steps 38 --pairs-per-step 3
timeout --kill-after=5s 35s python -m src.milestone_models deberta --verify-adapters
timeout --kill-after=5s 72s python -m src.milestone_models qwen-4b --limit-dev 10 --generate-dialogues 4
python -m src.milestone_dialogue_audit
python -m unittest discover -s tests -v
```

Technical results are under `experiments/milestone/`. The generated training and development scenarios are provisional. The [blind review packet](data/milestone/review_packet.json) contains unlabeled candidate documents, and the [split manifest](data/milestone/splits.json) reserves a separate, currently empty final test partition.

## Initial CollectiveIR verification

In the initial seed, the corrected sampler changed selections for fully judged FreshStack pools, and the small technical seed still had identical coverage-aware and balanced selections. See the [review response](reports/review_response.md) and [follow-up verification](reports/follow_up_verification.md).

## Reproduce the lightweight pipeline

Python 3.11 or newer runs the corpus builder, lexical baseline and unit tests. Run these commands from the repository root.

```text
python scripts/build_corpus.py
python -m src.pilot
python -m unittest discover -s tests -v
python -m pip install -r requirements-audit.txt
python scripts/audit.py devbase
python scripts/audit.py freshstack
python scripts/audit.py procis
python -m scripts.mining_feasibility
```

The corpus builder fetches selected source files at the revisions in `configs/sources.json`. The Dev Knowledge Base and FreshStack corpus samples use viewer endpoints, while the FreshStack query files use pinned Parquet URLs. The ProCIS audit uses seekable HTTP range reads and enforces a download budget. The full Dev Knowledge Base audit uses `python -m scripts.devbase_census <parquet-directory>` with the pinned train and test files renamed to `train.parquet` and `test.parquet`. Run that census on the university worker.

## Reproduce the GPU verification

The tested environment was a single RTX 3080 on `dsiofir01` through `dsihead`. Use Python 3.12 with [the GPU dependency pins](requirements-gpu.txt) or the existing container identified in the compute report. Expose a single GPU and keep Hugging Face caches on worker storage. Use a time limit for each verification process. Current outputs go to `experiments/revised/`. The initial work remains in `experiments/pilot/` with its original configuration snapshots.

```text
python -m src.lora_smoke deberta
python -m src.lora_smoke qwen-reranker --steps 12
python -m src.language_model --scenarios 2 --rank
python -m src.language_model --model qwen-4b --scenarios 2 --rank
python -m src.pretrained qwen-reranker --max-scenarios 2 --max-input 1024 --oracle --generated --tag decomposition
python -m src.label_audit --limit 36
python -m scripts.token_budget_audit
python -m scripts.audit_generated_dialogues
```

Rerankers use the candidates emitted by the lexical run. The oracle receives separately written canonical requirements, and the generated stage scores the extracted subqueries against the same pool. The LoRA checks repeat a single classified pair and verify checkpoint reload. See the result files for truncation, model revisions and measured updates.

Use `--generated-from` with the revised reranker to select a new extraction artifact. Without that option, `--generated` uses the saved extraction from the original comparison.

For the four-case dialogue and binary-score check, run:

```text
python -m src.language_model --model qwen-4b --scenarios 4 --scenario forest-oob --scenario tree-monotone --scenario preload-vector-index --scenario vector-filtered --skip-search --rank --rank-scenarios 1
```

## Read the results

| Report | Contents |
|---|---|
| [Review response and revised results](reports/review_response.md) | Changes, new measurements and answers to the 18 initialization questions |
| [Decision log](reports/decision_log.md) | Recommendation, evidence, trade-offs and next milestone |
| [Corpus audit](reports/corpus_audit.md) | Dev Knowledge Base, FreshStack, ProCIS and evidence retention |
| [Initial pilot results](reports/pilot_results.md) | Original nine-case baseline, retained for provenance |
| [Literature review](reports/literature_review.md) | Overlapping methods and the remaining research question |
| [Data methodology](reports/data_methodology.md) | Label definitions, evidence, scenarios and review protocol |
| [Model comparison](reports/model_comparison.md) | Checkpoints, context limits, interfaces and status |
| [Compute feasibility](reports/compute_feasibility.md) | Hardware, versions, peak memory and runtime |
| [Course requirements](reports/course_requirements.md) | Course alignment and outstanding qualifications |

The [corpus manifest](data/manifests/corpus.json) records each document's source, revision, license and content hash. The [split manifest](data/manifests/splits.json) assigns all seed data to development. The [review packet](data/processed/human_review.json) supplies unlabeled candidates and requirement text for independent annotation.
