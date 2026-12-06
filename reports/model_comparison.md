# Model comparison

This report records the original model comparison. [Revised model checks](review_response.md)

| Checkpoint | Role and interface | Context | License | Status |
|---|---|---|---|---|
| [BGE base English v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | Encoder, normalized CLS embeddings with query instruction | 512 tokens | MIT | Evaluated as dense and BM25+RRF |
| [Qwen3 Embedding 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | Decoder, normalized last-token embeddings with query instruction | Card 32K, pilot 4,096 | Apache-2.0 | Evaluated as dense and BM25+RRF |
| [BGE Reranker Base](https://huggingface.co/BAAI/bge-reranker-base) | Encoder cross-encoder, scalar sequence-classification logit | Pilot 512 | MIT | Evaluated on the fixed pool |
| [Qwen3 Reranker 0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | Decoder, final yes logit minus no logit | Card 32K, pilot 4,096 | Apache-2.0 | Evaluated directly and with gold subqueries using RRF |
| [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B) | Prompted extraction, rewriting and explicit checking via chat template | Card 32,768 native | Apache-2.0 | Revision pinned, prompting pending |
| [DeBERTa v3 Base](https://huggingface.co/microsoft/deberta-v3-base) | Encoder starting point for supervised pairwise training | Configure and verify a 512-token budget | MIT | Tiny architecture training test only |

All measured checkpoints came from public Hugging Face revisions recorded in [model configuration](../configs/models.json). Model loading succeeded on the cluster. Qwen reranking uses the official yes/no template and a pilot-specific technical instruction. The input builder tokenizes the header and document separately before concatenation. Test exact tokenization against the model-card implementation before treating scores as an official reproduction.

Qwen3 with reference subqueries had the highest measured Full@1 and nDCG@10. BM25 and Qwen embeddings both achieved 6/9 Full@1, compared with 5/9 for direct Qwen reranking. All tested retrievers preserved every known positive at ten results. The 512-token encoder systems discarded more input than Qwen in this initial comparison. Future comparisons should include identical retrieved passages, a matched token-budget experiment and a larger indexed collection. [Pilot scores](pilot_results.md)

Remaining model comparisons include generated consolidated/decomposed queries, direct prompted Qwen3-4B, explicit requirement checking, and fine-tuned direct ranking. The gold decomposition run assumes correct extraction and evaluates ranking conditional on a fixed pool. It does not measure production extraction errors or latency.
