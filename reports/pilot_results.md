# Pilot results

This report records the original nine-case seed. [Implementation review and revised results](review_response.md)

Nine development instances cover eight underlying scenarios and one counterfactual. The corpus contains 24 source documents and 18 known positive scenario–document pairs. Results are descriptive and depend on the current provisional evidence judgments. Recall uses known joint positives. Pairwise accuracy uses only full-versus-partial pairs where both documents occur in the evaluated list. The number of pairs can differ across retrievers. The rerankers and oracle operate on the same ten BM25 candidates per scenario.

| Method on multiparty input | Full@1 | Full Hit@5 | Recall@10 | Partial pair accuracy | Coverage@1 | Contradiction@1 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 6/9 | 9/9 | 1.000 | .652 | .741 | 0/9 | .819 |
| BM25 requirement queries + RRF | 3/9 | 9/9 | 1.000 | .580 | .500 | 1/9 | .687 |
| BGE embedding | 2/9 | 6/9 | 1.000 | .464 | .333 | 0/9 | .604 |
| BGE + BM25 RRF | 4/9 | 8/9 | 1.000 | .577 | .593 | 1/9 | .725 |
| Qwen3 embedding | 6/9 | 7/9 | 1.000 | .583 | .741 | 0/9 | .792 |
| Qwen3 embedding + BM25 RRF | 5/9 | 8/9 | 1.000 | .563 | .667 | 0/9 | .794 |
| BGE encoder reranker | 3/9 | 7/9 | 1.000 | .607 | .407 | 0/9 | .649 |
| Qwen3 direct reranker | 5/9 | 9/9 | 1.000 | .801 | .741 | 1/9 | .854 |
| Qwen3 oracle decomposition + RRF | 7/9 | 9/9 | 1.000 | .854 | .852 | 0/9 | .897 |

Full@1 was 6/9 for each BM25 presentation. The noisy version reduced Hit@5 to 8/9. Identical lexical scores for single- and multi-speaker variants provide a useful control in this vocabulary. Neural speaker and noise effects remain unmeasured.

## Examples

- **Monotone tree.** BM25 ranked SVC first. It documents class weights but does not establish impurity importance or monotone positive-class probability. Direct Qwen placed a full match first.
- **Build the vector index before loading rows.** BM25 chose a half-precision indexing example that did not establish build timing or cosine indexing. Direct Qwen chose IVFFlat, whose docs recommend creating the index after loading data. Per-requirement Qwen scoring placed HNSW first.
- **Hamming and Jaccard ANN.** Both Qwen ranking modes preferred Binary Vectors, which describes exact distance operators. The HNSW section establishes approximate index operator classes for both. This misses the index scope despite close lexical overlap.
- **Counterfactual build objective.** Changing the deployment priority to faster builds after loading switches the known positive from HNSW to IVFFlat. BM25 followed the change. Qwen direct and oracle preferred HNSW for the changed request.

## Negative selection

Seven of nine instances supported at least two partial candidates in the small corpus. Forest pruning and filtered vector search had zero partial candidates under the current judgments. With two negatives per eligible scenario, N2 and N3 selected the same IDs in all nine scenarios, including the two empty cases. For binary ANN both selected negatives lacking Jaccard index evidence. For the sparse linear case both selected candidates missing the same requirements. No real N4 cases were curated into this seed. The scope test exercises N4 logic on a synthetic example.

The sample verifies the mining and evaluation code and exposes ranking errors. It cannot estimate a training benefit, identify a better recall method at this cutoff, or isolate speaker effects. Wider candidate pools and reviewed near misses that cover different failure identities are the next experimental dependency. [Saved predictions, pools and negatives](../experiments/pilot/)
