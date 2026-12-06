# Compute feasibility

This report records the initial verification. [Real pretrained LoRA checks](review_response.md)

| Location | Verified environment |
|---|---|
| Local Windows 11 Pro | Python 3.11.9, Intel i5-13400F with 10 cores and 16 logical threads, about 15.8 GiB visible RAM, RTX 4070 with 12,282 MiB, about 881 GiB free on C. System Python lacks PyTorch and Transformers. |
| University login host | SSH to dsihead succeeded. Linux x86_64, Python 3.9.25, 20 visible CPU threads, 62 GiB RAM. Shared home was nearly full. |
| GPU worker through dsihead | dsiofir01, four RTX 3080 cards with 10,240 MiB each, driver 580.95.05. Three cards reported low occupancy at preflight. Worker temporary filesystem had about 278 GiB free. |
| Container used | Python 3.12, PyTorch 2.11.0+cu130, Transformers 5.8.0, CUDA 13.0. Tested image ID sha256:e569e9c4ff3b71716afbc051fd371d2dbf3bb9b49afff7186ee7f0b4808675a0. |

Lightweight audits and BM25 ran locally. All project GPU work ran on card 1 on the worker through dsihead. Bounded verification used existing software from a local container image and temporary worker storage. Selecting by UUID failed through the container runtime. The worker index succeeded. A checkpoint import initially failed under the numeric container user, then worked with USER and LOGNAME supplied. One bounded multi-model batch ended before completing Qwen embeddings. A short follow-up completed the embedding run and training mechanics check. Card 1 returned to 4 MiB and 0% utilization after the last run.

| GPU experiment | Load seconds | Mean query ms | Peak allocated / reserved MiB | Truncated inputs |
|---|---:|---:|---:|---:|
| BGE embedding | 11.03 | 15.2 | 262 / 286 | 13 |
| Qwen3 embedding | 8.00 | 24.5 | 2,126 / 2,548 | 0 |
| BGE reranker | 15.90 | 82.2 | 581 / 596 | 67 |
| Qwen3 reranker direct | 8.27 | 1,239.8 | 1,417 / 1,630 | 0 |
| Qwen3 oracle | shared | 3,222.9 | shared | 0 |

Embedding indexing took 0.37 s for BGE and 2.20 s for Qwen across 24 documents. Query latencies are means over nine cases. Dense timing excludes indexing. Reranking scores ten candidates per query. The direct Qwen path processed about 0.81 queries/s, and the gold oracle took about 2.6 times as long, excluding requirement extraction. Reranker peak memory is for the complete process, including oracle when applicable. Load times include local cache or network effects and are not controlled cold-load measurements.

The tiny synthetic training check ran 25 updates per randomly initialized architecture and verified nonzero gradients, the expected score direction and checkpoint reload. DeBERTa loss fell from 0.693141 to 3.11e−7 and Qwen loss from 0.685692 to 1.21e−5. The tiny runs peaked at 17.56 and 17.78 MiB allocated. These measurements validate mechanics. Actual pretrained fine-tuning memory and speed remain open, including target-adapter support and input truncation under training. [Smoke artifact](../experiments/pilot/training_smoke.json)

The measured inference checkpoints fit within one RTX 3080 at the tested sizes. Prompted Qwen3-4B and real fine-tuning have no measured runtime here. FP16 weights for 4B parameters alone are roughly 7.45 GiB, before activation and cache allocations. A quantized checkpoint or tighter context budget is a practical candidate for a later short test. The study budget should be based on actual pretrained pairwise updates per second after selecting model length, precision, LoRA targets and feasible matching strata.
