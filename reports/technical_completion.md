# SynapseIR final technical completion

The live demonstration, complete review inventory, and registered scoring workflow are ready. The original review packet remains intact. Genuine reviewer returns, adjudication and held-out case collection are the remaining technical dependencies.

## Relevance review coverage

The nine methods produced **443 distinct first-ranked case-document pairs** across 104 conversations. Of those, 84 occur in the original 87-item packet. Among the 359 outside it, 83 have a decisive original benchmark label and **276 need supplementary review**, including eight recommendations on the three designated no-answer conversations. The original packet keeps its three items outside the nine-method first-rank inventory. The private coordinator priority file flags **50 new pairs** that can affect a focus comparison whose provisional interval touches zero. These 50 principally affect RRF versus the large rerankers. The pretrained-versus-adapted comparisons already have their provisionally unresolved discordant pairs in the original packet.

| Method | First ranks in original packet / supplement, out of 104 | Provisional supported / unresolved, out of 101 | Source-audited accuracy bounds | Original plus independent bounds |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 13 / 68 | 34 / 65 | 34 to 99 | 23 to 101 |
| Qwen Embedding | 9 / 64 | 37 / 60 | 37 to 97 | 31 to 101 |
| RRF | 10 / 56 | 49 / 50 | 49 to 99 | 38 to 101 |
| BGE on RRF | 20 / 51 | 49 / 46 | 49 to 95 | 33 to 101 |
| Zero-shot prompted Qwen | 3 / 83 | 20 / 81 | 20 to 101 | 18 to 101 |
| Pretrained Qwen 0.6B | 50 / 8 | 73 / 14 | 73 to 87 | 45 to 100 |
| Graded partial Qwen 0.6B | 52 / 7 | 70 / 17 | 70 to 87 | 44 to 100 |
| Pretrained Qwen 4B | 33 / 14 | 83 / 5 | 83 to 88 | 57 to 101 |
| Ordinary Qwen 4B seed 42 | 30 / 15 | 84 / 4 | 84 to 88 | 59 to 101 |

Bounds are counts out of 101 answerable cases. Source-audited bounds credit original references and provisional source judgments, with independent adjudications taking precedence when available. Original-plus-independent bounds leave provisional judgments unresolved. Missing evidence stays unresolved. When two methods choose the same unresolved pair, it cancels in the paired calculation. These bounds measure uncertainty about relevance labels. Sampling uncertainty is reported separately in the matched comparison.

| Paired difference, in cases | Source-audited bounds | Original-plus-independent bounds |
| --- | ---: | ---: |
| Pretrained 4B minus RRF | -16 to +39 | -39 to +58 |
| Ordinary 4B minus RRF | -15 to +39 | -37 to +58 |
| Ordinary 4B minus pretrained 4B | 0 to +1 | -2 to +4 |
| Graded partial 0.6B minus pretrained 0.6B | -5 to +2 | -9 to +8 |

The archive-reference improvement from 38/101 to 57/101 is an observed benchmark change. The full relevance comparison remains uncertain. The JSON includes all 36 method pairs. [Review coverage and paired bounds](../experiments/final_checks/open_review_coverage.json) | [Known-reference comparison](../experiments/final_checks/presentation_baselines.json)

## Live demonstration

Start PowerShell at the project root and use the existing private corpus, eight Qwen section-index shards and LoRA adapters on the PC. Use an environment with the repository's CUDA pins or create an isolated Windows environment as shown. The first run fetches the pinned embedding and reranking base weights. [Pinned dependencies](../requirements-gpu.txt) | [Windows PyTorch CUDA wheel index](https://download.pytorch.org/whl/cu130/torch/)

```powershell
$demoEnv = Join-Path $env:LOCALAPPDATA 'SynapseIR\live-venv'
python -m venv $demoEnv
$demoPython = Join-Path $demoEnv 'Scripts\python.exe'
& $demoPython -m pip install -r requirements-gpu.txt numpy
$env:CUDA_VISIBLE_DEVICES = '0'
& $demoPython -m scripts.live_demo --conversation data/raw/live_demo/multi-platform-build.txt --output data/raw/live_demo/my-first-demo.json
```

Open the generated `data/raw/live_demo/my-first-demo.html` in the browser. To use another conversation, provide a UTF-8 text file with at least two named speakers and a colon before each turn, and choose a fresh JSON output path. The HTML shows the input, consolidated query, BM25, semantic and RRF orders, both reranker scores, source URLs and passages. Both rerankers see the same RRF shortlist. The compact default compares the pretrained and graded partial 0.6B checkpoints. The optional `--size 4b` uses the pretrained and ordinary seed-42 4B checkpoints. Scores are ranking margins and the demo ranks candidates without automatic rejection.

| New development conversation | BIU RTX 3080 run | Observed output |
| --- | ---: | --- |
| Multi-platform build and registry cache | 22.15 s | BM25, semantic retrieval, RRF and both rerankers put Docker's multi-platform page first. The two reranker margins were 5.8125 and 3.3125. |
| Laravel queue observability | 22.19 s | RRF ranked Kubernetes Job first. Both rerankers preferred Redis client error handling, with margins 0.4375 and 1.0. No laravel.com source reached the shortlist. |

These are newly written development smoke cases with no independent relevance labels. Both used 20 candidates and no selected passage exceeded the rerank token budget. SHA-256-verified JSON and HTML are on the PC in `data/raw/live_demo/`. Worker staging was removed after verification. The inference smoke ran in the BIU container. For the archive-based CPU fallback, run `python -m scripts.presentation_baselines demo --case remote-context`. [Live implementation](../scripts/live_demo.py) | [Exact smoke results](../experiments/final_checks/technical_completion_audit.json)

## Reviewer workflow

The PC handoffs are `data/raw/validation/` for the original 87 items and `data/raw/validation/supplement/` for the additional 276. Send each reviewer only their own `reviewer-a.html` or `reviewer-b.html` from each packet. Reviewers work separately and export complete JSON. Preserve the matching coordinator files. The private `supplement_priority_private.json` is for the coordinator. The interface withholds method, rank and earlier judgments.

The commands below use suggested private names for the two returns and the adjudicator's return in each packet folder. Run each `adjudicate` step after both reviewers respond. It reports overall and requirement-level agreement, Cohen's kappa and disputes, then builds an HTML adjudication file. Finalize each packet after the third reviewer resolves those disputes and exports the confirmed result.

```powershell
python -m scripts.research_review adjudicate --a data/raw/validation/return-a.json --b data/raw/validation/return-b.json
python -m scripts.research_review finalize --a data/raw/validation/return-a.json --b data/raw/validation/return-b.json --decisions data/raw/validation/return-adjudicator.json
python -m scripts.research_review adjudicate --folder data/raw/validation/supplement --a data/raw/validation/supplement/return-a.json --b data/raw/validation/supplement/return-b.json
python -m scripts.research_review finalize --folder data/raw/validation/supplement --a data/raw/validation/supplement/return-a.json --b data/raw/validation/supplement/return-b.json --decisions data/raw/validation/supplement/return-adjudicator.json
python -m scripts.open_review_coverage
python -m scripts.consolidate_validation
```

The last two commands recompute the nine-method audit and archived Qwen comparisons from available independent judgments. Their default outputs are private. The original files can still be used if only their returns have arrived. To regenerate the supplement in a separate folder on a matching workspace, use `python -m scripts.research_review open-supplement --folder data/raw/validation/supplement-copy`. [Original review process](independent_validation.md)

## Registered independent evaluation

Verified seven registered arm definitions, five adapter weight and configuration hash pairs, eight dense index shards, the 3,250-parent and 52,245-section archive, the 300-case training snapshot and both review packets. The live smoke verified loading the compact model and adapter. Earlier archived runs establish prior execution of the 4B assets. The scoring host may need to fetch the pinned base weights. The model registration remains unchanged. The freeze exclusions now also include the latest baseline first-ranked sources and inspected live development sources. [Registration](../data/final_checks/validation_registration.json) | [Technical verification](../experiments/final_checks/technical_completion_audit.json)

Follow the [held-out intake, reviewer, freeze and scoring commands](../data/final_checks/independent_test_intake.md). Collect consented natural technical conversations, versioned source alternatives and adjudicated evidence. Freeze the genuine judgments and give the scoring operator the blinded plan and manifest. The primary pair remains `base-4b` versus `ordinary-4b` at 512 tokens. Run the following registered compact secondary comparison after the same genuine freeze.

```powershell
python -m scripts.validation_registration score --arm base-0.6b --plan data/raw/validation/heldout/blind_plan.json --freeze data/raw/validation/heldout/freeze.json
python -m scripts.validation_registration score --arm partial-0.6b --plan data/raw/validation/heldout/blind_plan.json --freeze data/raw/validation/heldout/freeze.json
python -m scripts.score_independent_test evaluate data/raw/validation/heldout/independent_final.json data/raw/validation/heldout/freeze.json data/raw/validation/heldout/blind_plan.json --arm base-0.6b --predictions data/raw/validation/heldout/independent-base-0.6b-eval.json --output data/raw/validation/heldout/base-compact-metrics.json
python -m scripts.score_independent_test evaluate data/raw/validation/heldout/independent_final.json data/raw/validation/heldout/freeze.json data/raw/validation/heldout/blind_plan.json --arm partial-0.6b --predictions data/raw/validation/heldout/independent-partial-0.6b-eval.json --baseline data/raw/validation/heldout/base-compact-metrics.json --output data/raw/validation/heldout/partial-compact-metrics.json
```

A separate end-to-end test is feasible with a frozen retrieval universe containing independently verified positives from unfamiliar technical source families. Register the corpus, index revision, BM25 and fusion settings, depths and model arms before revealing judgments. Pool and blind examples across systems and independently judge some sources outside those pools to assess their coverage. Report known-reference shortlist hit, rank-one satisfaction, opportunity-conditioned success, rejection and unresolved bounds. Reliable full-corpus recall additionally needs a defensible denominator of relevant documents. Keep the fixed-pool registration separate.

## Retrieved-negative decision

The adapted compact run has 44 archived first-ranked references and 26 supported alternatives. Among the other 31 answerable conversations, nine lack a known reference in the top 20 and the chosen source is not established as full. With a reference available in the other 22, seven first recommendations are resolved partial matches, four are resolved incompatible, and eleven are unresolved. One additional success is a supported alternative on a case with the archived reference missing from retrieval. That distinction prevents assigning every exact-reference miss to retrieval or ranking failure.

The four incompatibilities include a categorical-feature API mismatch, seconds versus milliseconds, an opposite list endpoint, and a changeset interface outside the requested single-statement update. The selected full-reference passages on the dataclass and WAL examples omit `frozen=True` and `checkpointing` respectively, although the archived documents contain them. These are concrete passage omissions. The partition has zero other decisively labeled ranking errors with a known reference available.

The compact adapter changed its first choice on 13 answerable cases. Seven remained supported, two stayed unresolved, one switched between two resolved partial options, and three moved from supported to unresolved. **None moved from a supported first recommendation to a resolved partial or incompatible one.** The shared partial-match errors make retrieved negatives a plausible future intervention. They do not isolate candidate construction as the reason for the fixed/open gap. Defer further training until independent labels can resolve these reversals and separate passage omissions from ranking mistakes. [Case IDs, transitions and passage probes](../experiments/final_checks/technical_completion_audit.json)

## Experiment inventory and final submission gate

The [technical audit](../experiments/final_checks/technical_completion_audit.json) records exact paths and SHA-256 fingerprints for representative artifacts in every requested experiment family.

| Area | Results and figures |
| --- | --- |
| Nine baselines and two Qwen sizes | [Per-case matched results](../experiments/final_checks/presentation_baselines.json) and [comparative tables](comparative_validation.md) |
| Objectives, hard and partial negatives, requirement balancing, and counterfactuals | [Completion study](completion_milestone.md), [sampling exposure changes](../experiments/completion/sampling_interventions.json) and [matched local 4B runs](../experiments/final_checks/local_4070_summary.json) |
| FollowIR, technical, mixed and sequential variants | [Matched results and exposure tables](completion_tables.md) |
| ProCIS training, behavioral supervision and artificial documents | [Completion archive](../experiments/completion/) with the `procis-*-train.json`, `behavior-compact-train.json` and `artificial-compact-train.json` families |
| Learning curves and matched exposures | [Checkpoint curves](figures/completion_learning.png) and the `scale-*-train.json` manifests in the completion archive |
| Three seeds, context, FreshStack, natural ProCIS and rejection | [Final analytics](../experiments/final_checks/final_comparisons.json) and [experiment notes](final_checks.md) |
| EDA, splits and examples | [EDA JSON](../experiments/final_checks/presentation_eda.json), [structure figure](figures/presentation_eda_structure.png), [length figure](figures/presentation_eda_lengths.png) and [archived cases](presentation_evidence.md) |
| Checkpoint folders and hashes | [Registered catalog](../data/final_checks/validation_registration.json), with weights under `data/raw/completion_adapters/` |

Before final technical submission, obtain both genuine reviewer returns, adjudicate disagreements, recompute open accuracy, then collect and freeze the independent technical test and score the registered comparisons. If independent inputs are unavailable by the deadline, report the measured development conclusions and mark independent results pending. No new training or sealed test scoring was executed in this pass.
