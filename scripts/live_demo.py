"""Run live retrieval and matched reranking against the frozen technical corpus."""
import argparse
import html
import math
import time
from pathlib import Path

from scripts.research_review import save, speaker_turns
from scripts.summarize_final_checks import plan_hash
from scripts.validation_registration import checked_registry
from src.accuracy_sections import INDEX, aggregate
from src.evidence_context import choose_context
from src.learning import load_model, relevance
from src.optimization_retrieval import SectionBM25, corpus, encode, load_encoder, ranked
from src.pilot import ROOT, load, order, rrf
from src.pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids
from src.qwen_research import representation

NAME = "qwen-embedding"
ARMS = {"compact": "partial-0.6b", "4b": "ordinary-4b"}


def checked_shards(parents, hashes):
    expected = load("experiments/learning/retrieval.json")["corpus_sha256"]
    if hashes != expected:
        raise ValueError("The local corpus does not match the frozen open snapshot")
    revision = load("configs/models.json")[NAME]
    end = 0
    paths = []
    for manifest in sorted((INDEX / NAME).glob("*.json")):
        meta = load(manifest)
        vector = manifest.with_suffix(".npy")
        if (meta["first"] != end or meta["last"] <= end
                or meta["metadata"]["model"] != revision or meta["metadata"]["corpus_sha256"] != hashes
                or meta["sha256"] != plan_hash(vector)):
            raise ValueError(f"Index shard differs from its archived manifest: {manifest.name}")
        paths.append((vector, meta["last"] - end))
        end = meta["last"]
    if end != sum(map(len, parents.values())):
        raise ValueError("Restore the eight archived Qwen section-index shards")
    return paths


def retrieve(parents, shards, query, embedding):
    import numpy as np

    urls = list(parents)
    owners = np.repeat(np.arange(len(urls)), [len(group) for group in parents.values()])
    texts = {i: row["title"] + "\n" + row["text"]
             for i, row in enumerate(row for group in parents.values() for row in group)}
    lexical = SectionBM25(texts).score(query)
    bm25 = ranked(lexical.values(), [urls[owners[i]] for i in lexical], depth=100)
    vectors = []
    for path, size in shards:
        values = np.load(path, allow_pickle=False)
        if values.shape != (size, embedding.shape[0]):
            raise ValueError(f"Unexpected index dimensions: {path.name}")
        vectors.append(values.astype("float32") @ embedding)
    similarity = np.concatenate(vectors)
    dense_all = dict(zip(urls, aggregate(similarity, owners, len(urls), "top-two").tolist(), strict=True))
    semantic = {url: dense_all[url] for url in order(dense_all)[:300]}
    fused = rrf([semantic, {url: -i for i, url in enumerate(bm25)}])
    return bm25, semantic, {url: fused[url] for url in order(fused)[:20]}


def score_both(query, passages, arm):
    import torch
    from peft import PeftModel

    adapter = ROOT / arm["adapter"]
    if any(plan_hash(adapter / f) != arm[key] for f, key in (
        ("adapter_config.json", "adapter_config_sha256"), ("adapter_model.safetensors", "weight_sha256")
    )):
        raise ValueError("Restore the registered adapter and configuration")
    base, tokenizer, _ = load_model(arm["model"])
    model = PeftModel.from_pretrained(base, adapter).eval()
    answers = yes_no_ids(tokenizer)
    ids = list(passages)
    base_scores, adapted_scores = {}, {}
    truncated = 0
    with torch.inference_mode():
        for offset in range(0, len(ids), 4):
            subset = ids[offset:offset + 4]
            inputs, count = qwen_batch(tokenizer, query, [passages[url] for url in subset], 512, RANK_INSTRUCTION)
            truncated += count
            inputs = inputs.to("cuda")
            with model.disable_adapter():
                before = relevance(model, inputs, answers).tolist()
            after = relevance(model, inputs, answers).tolist()
            if not all(map(math.isfinite, before + after)):
                raise ValueError("Reranker emitted a nonfinite score")
            base_scores.update(zip(subset, before, strict=True))
            adapted_scores.update(zip(subset, after, strict=True))
    return base_scores, adapted_scores, truncated


def run(conversation, size):
    import torch

    if len({speaker.casefold() for speaker, _ in speaker_turns(conversation)}) < 2:
        raise ValueError("Enter at least two nonempty turns with distinct speaker names")
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA GPU")
    start = time.perf_counter()
    query, = representation(conversation, "consolidated")
    parents, hashes = corpus()
    shards = checked_shards(parents, hashes)
    arm_name = ARMS[size]
    arm = checked_registry()["arms"][arm_name]
    encoder, tokenizer = load_encoder(NAME)
    vector = encode(encoder, tokenizer, NAME, [query], query=True, limit=192).numpy()[0]
    del encoder, tokenizer
    torch.cuda.empty_cache()
    bm25, dense, fused = retrieve(parents, shards, query, vector)
    if not fused:
        raise ValueError("No candidates were retrieved")
    titles = {url: rows[0]["title"] for url, rows in parents.items()}
    texts = {url: choose_context({"title": titles[url], "text": "\n\n".join(row["text"] for row in parents[url])},
                                 conversation, diversified=True, budget=1600) for url in fused}
    before, after, truncated = score_both(query, texts, arm)

    def ranking(scores):
        return [{"url": url, "title": titles[url], "score": scores[url]} for url in order(scores)[:20]]

    return {"mode": "live-development", "conversation": conversation, "consolidated_query": query,
            "models": {"embedding": load("configs/models.json")[NAME], "reranker": arm["revision"], "adapter": arm_name},
            "corpus_sha256": hashes, "query_token_limit": 192, "reranker_token_limit": 512,
            "reranker_truncated_candidates": truncated, "passages": texts,
            "rankings": {"bm25": ranking(bm25), "semantic": ranking(dense), "rrf": ranking(fused),
                         "pretrained": ranking(before), "adapted": ranking(after)},
            "seconds": time.perf_counter() - start}


def render(result):
    esc = html.escape
    parts = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>SynapseIR live comparison</title>",
             "<style>body{font:16px system-ui;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#122035}table{border-collapse:collapse;width:100%}td,th{padding:.35rem;border-bottom:1px solid #bbb;text-align:left}pre{white-space:pre-wrap}summary{cursor:pointer}a{overflow-wrap:anywhere}</style>",
             "<h1>SynapseIR live comparison</h1><p>Development input. Scores are ranking signals.</p>",
             f"<h2>Conversation</h2><pre>{esc(result['conversation'])}</pre>",
             f"<h2>Consolidated query</h2><pre>{esc(result['consolidated_query'])}</pre>"]
    titles = {"pretrained": "Pretrained reranker", "adapted": "Adapted reranker", "bm25": "BM25",
              "semantic": "Qwen Embedding", "rrf": "RRF"}
    for arm in ("pretrained", "adapted", "bm25", "semantic", "rrf"):
        rows = result["rankings"][arm]
        parts.extend([f"<details{' open' if arm in {'pretrained', 'adapted'} else ''}><summary>{titles[arm]}</summary>",
                      "<table><thead><tr><th>Rank</th><th>Document</th><th>Score</th></tr></thead><tbody>"])
        for rank, row in enumerate(rows, 1):
            url = esc(row["url"], quote=True)
            label = esc(row["title"])
            link = f'<a href="{url}">{label}</a>' if row["url"].startswith("https://") else label
            passage = result["passages"].get(row["url"])
            evidence = (f"<details><summary>Selected passage</summary><pre>{esc(passage)}</pre></details>"
                        if passage and arm in {"pretrained", "adapted"} else "")
            parts.append(f"<tr><td>{rank}</td><td>{link}<br>{url}{evidence}</td><td>{row['score']:+.5f}</td></tr>")
        parts.append("</tbody></table></details>")
    return "\n".join(parts) + "</html>\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversation", type=Path, required=True, help="UTF-8 text with one named speaker per turn")
    parser.add_argument("--output", type=Path, required=True, help="New .json file with an accompanying .html report")
    parser.add_argument("--size", choices=ARMS, default="compact")
    args = parser.parse_args()
    page = args.output.with_suffix(".html")
    if args.output.suffix != ".json" or args.output.exists() or page.exists():
        parser.error("Choose a fresh .json output")
    result = run(args.conversation.read_text(encoding="utf-8-sig"), args.size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, result)
    with page.open("x", encoding="utf-8") as stream:
        stream.write(render(result))
    print(f"{page} | {result['seconds']:.2f}s")


if __name__ == "__main__":
    main()
