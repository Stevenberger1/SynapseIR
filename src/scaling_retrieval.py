"""Audit full-index lexical retrieval and rerank a shared open candidate set."""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from .evidence_context import choose_context
from .pilot import BM25, ROOT, load, order, rrf, tokens, write
from .pretrained import EMBED_INSTRUCTION, RANK_INSTRUCTION, qwen_batch, yes_no_ids
from .qwen_research import data_sources, representation

OUT = Path("experiments/scaling")
SHORTLIST = "data/raw/scaling_shortlist.json"


def page_key(url):
    return urlsplit(url)._replace(scheme="https", query="").geturl().rstrip("/")


def version_alias(url):
    value = urlsplit(url)
    if value.hostname and value.hostname.endswith(".docs.kubernetes.io"):
        return page_key(value._replace(netloc="kubernetes.io").geturl())
    return page_key(url)


def parent_ranking(scores, sections, limit):
    seen, result = set(), []
    for section in order(scores):
        parent = page_key(sections[section]["url"])
        if parent in seen:
            continue
        seen.add(parent)
        result.append(section)
        if len(result) == limit:
            break
    return result


class SectionBM25:
    def __init__(self, documents):
        if not documents:
            self.postings = {}
            return
        base = BM25(documents)
        weights = {term: math.log1p((len(documents) - count + .5) / (count + .5))
                   for term, count in base.df.items()}
        self.postings = {term: [] for term in base.df}
        for doc, counts in base.counts.items():
            norm = 1.2 * (.25 + .75 * base.lengths[doc] / base.avg)
            for term, count in counts.items():
                self.postings[term].append((doc, weights[term] * (2.2 * count) / (count + norm)))

    def score(self, query):
        values = Counter()
        for term in sorted(set(tokens(query)) & self.postings.keys()):
            for doc, value in self.postings[term]:
                values[doc] += value
        return values


def metrics(rows):
    counts = Counter(cases=len(rows))
    limit = max((len(row["states"]) for row in rows), default=0)
    for row in rows:
        counts["exact_available"] += row["exact_available"]
        counts["alias_available"] += row["alias_available"]
        for k in (cutoff for cutoff in (1, 10, 20, 40, 50, 100) if cutoff <= limit):
            hits = row["states"][:k]
            counts[f"exact_hit_at_{k}"] += "positive" in hits
            counts[f"known_or_version_alias_hit_at_{k}"] += any(x in {"positive", "version_alias"} for x in hits)
            targets = row.get("exact_positive_count", 0)
            if targets:
                counts[f"known_positive_macro_recall_at_{k}"] += hits.count("positive") / targets / len(rows)
        counts["unjudged_top_one"] += row["states"][:1] == ["unjudged"]
    return counts


def make_result(case, docs, candidates, universe, group, alias_universe):
    positives = {page_key(docs[d]["url"]) for d in case["positive_ids"]}
    aliases = {version_alias(u) for u in positives}
    labeled = {page_key(docs[d]["url"]) for d in case["candidate_ids"]}
    states = []
    for url in candidates:
        url = page_key(url)
        if url in positives:
            states.append("positive")
        elif url in labeled:
            states.append("provisional_nonmatch")
        elif version_alias(url) in aliases:
            states.append("version_alias")
        else:
            states.append("unjudged")
    return {"scenario": case["id"], "group": group, "urls": candidates, "states": states,
            "exact_positive_count": len(positives),
            "exact_available": bool(positives & universe), "alias_available": bool(aliases & alias_universe)}


def output(name, rows, **metadata):
    groups = sorted({row["group"] for row in rows})
    write(OUT / (name + ".json"), {"summary": metrics(rows),
          "groups": {group: metrics([row for row in rows if row["group"] == group]) for group in groups},
          "predictions": rows, **metadata})


def lexical(dataset, docs, pool_size, dense_size, supplemented):
    started = time.perf_counter()
    with (ROOT / "data/raw/broad_devbase_sections.jsonl").open(encoding="utf-8") as stream:
        sections = {row["id"]: row for row in map(json.loads, stream)}
    pinned_aliases = set()
    if supplemented:
        with (ROOT / "data/raw/official_supplement_sections.jsonl").open(encoding="utf-8") as stream:
            official = {row["id"]: row for row in map(json.loads, stream)}
        sections.update(official)
        pinned_aliases = {version_alias(row["url"]) for row in official.values()
                          if version_alias(row["url"]) != page_key(row["url"])}
    universe = {page_key(row["url"]) for row in sections.values()}
    aliases = {version_alias(u) for u in universe}
    bm25 = SectionBM25({d: x["title"] + "\n" + x["text"] for d, x in sections.items()})
    suffix = "-official" if supplemented else ""
    selections, records = {}, {}
    for group, cases in dataset["evaluation"].items():
        for case in cases:
            observed = case["queries"][0]
            direct, = representation(observed, "consolidated")
            scores = bm25.score(direct)
            variants = {"lexical-raw": bm25.score(observed), "lexical-consolidated": scores,
                        "lexical-decomposed": rrf([scores, *(bm25.score(q) for q in representation(observed, "decomposition"))])}
            if pinned_aliases:
                # The source policy selects the pinned workload chapter when a crawl duplicate also exists.
                variants["lexical-pinned-version"] = {
                    key: score for key, score in scores.items()
                    if page_key(sections[key]["url"]) not in pinned_aliases
                }
            for method, values in variants.items():
                ranking = parent_ranking(values, sections, pool_size)
                records.setdefault(method, []).append(make_result(case, docs, [sections[k]["url"] for k in ranking],
                                                                  universe, group, aliases))
                if method == "lexical-consolidated":
                    selections[case["id"]] = ranking[:dense_size]
    chosen = {d for rows in selections.values() for d in rows}
    by_url = {}
    for section in sections.values():
        key = page_key(section["url"])
        if key not in by_url:
            by_url[key] = []
        by_url[key].append(section["text"])
    data = {d: {**sections[d], "parent_text": "\n\n".join(by_url[page_key(sections[d]["url"])])} for d in sorted(chosen)}
    write(SHORTLIST.replace(".json", suffix + ".json"), {"candidates": data, "cases": selections, "universe": sorted(universe)})
    for method, rows in records.items():
        output(method + suffix, rows, sections=len(sections), parents=len(universe), wall_seconds_for_all_three=time.perf_counter()-started)
    review = {row["scenario"]: list(dict.fromkeys(url for candidate in records.values()
              for item in candidate if item["scenario"] == row["scenario"]
              for url, state in zip(item["urls"][:10], item["states"][:10], strict=True) if state == "unjudged"))
              for row in records["lexical-consolidated"]}
    write(OUT / f"open_candidate_review{suffix}.json", {"status": "Independent relevance review pending.", "candidate_urls": review})


def gpu_ranking(args, dataset, docs):
    import torch
    import transformers as tr
    import torch.nn.functional as F

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU")
    start = time.perf_counter()
    checkpoint = args.method if args.method in {"bge", "qwen-embedding"} else "qwen-reranker"
    model_id, revision = load("configs/models.json")[checkpoint]
    tokenizer = tr.AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left" if checkpoint.startswith("qwen") else "right")
    loader = tr.AutoModelForCausalLM if checkpoint == "qwen-reranker" else tr.AutoModel
    model = loader.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).cuda().eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ROOT / args.adapter).eval()
    suffix = "-official" if args.supplemented else ""
    shortlist = load(SHORTLIST.replace(".json", suffix + ".json"))
    cases = [(group, case) for group, rows in dataset["evaluation"].items() for case in rows]
    sections = shortlist["candidates"]
    universe = set(shortlist["universe"])
    aliases = {version_alias(u) for u in universe}
    records = {}

    @torch.inference_mode()
    def encode(texts, query=False):
        if checkpoint == "qwen-embedding" and query:
            texts = [f"Instruct: {EMBED_INSTRUCTION}\nQuery: {t}" for t in texts]
        if checkpoint == "bge" and query:
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        values = []
        for offset in range(0, len(texts), 32):
            inputs = tokenizer(texts[offset:offset+32], truncation=True, max_length=384, padding=True,
                               return_tensors="pt").to("cuda")
            last = model(**inputs).last_hidden_state
            values.append(F.normalize(last[:, 0 if checkpoint == "bge" else -1].float(), dim=1))
        return torch.cat(values)

    if checkpoint != "qwen-reranker":
        ids = list(sections)
        matrix = encode([sections[k]["title"] + "\n" + sections[k]["text"] for k in ids])
        queries = encode([representation(case["queries"][0], "consolidated")[0] for _, case in cases], query=True)
        lookup = {d: i for i, d in enumerate(ids)}
        for i, (group, case) in enumerate(cases):
            candidates = shortlist["cases"][case["id"]]
            dense = dict(zip(candidates, (matrix[[lookup[d] for d in candidates]] @ queries[i]).tolist(), strict=True))
            for method, ranking in ((checkpoint, order(dense)),
                                    (checkpoint + "-hybrid", order(rrf([dense, {d: -j for j, d in enumerate(candidates)}])))):
                records.setdefault(method, []).append(make_result(case, docs, [sections[k]["url"] for k in ranking],
                                                                  universe, group, aliases))
    else:
        yes, no = yes_no_ids(tokenizer)
        open_rankings = {} if args.pool == "lexical" else {
            row["scenario"]: row["urls"] for row in load(OUT / f"{args.pool}{suffix}.json")["predictions"]
        }
        for group, case in cases:
            q, = representation(case["queries"][0], "consolidated")
            candidates = shortlist["cases"][case["id"]]
            if args.pool == "lexical":
                ids = candidates[:args.top]
            else:
                ranking = open_rankings[case["id"]][:args.top]
                by_url = {sections[d]["url"]: d for d in candidates}
                ids = [by_url[url] for url in ranking]
            values = {}
            for offset in range(0, len(ids), 6):
                batch = ids[offset:offset+6]
                passages = [choose_context({**sections[k], "text": sections[k]["parent_text"]},
                                            case["queries"][0], diversified=True, budget=3600) for k in batch]
                inputs, _ = qwen_batch(tokenizer, q, passages, 1024, RANK_INSTRUCTION)
                with torch.inference_mode():
                    logits = model(**inputs.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
                    values.update(zip(batch, (logits[:, yes] - logits[:, no]).tolist(), strict=True))
            row = make_result(case, docs, [sections[k]["url"] for k in order(values)], universe, group, aliases)
            row["scores"] = list(values[k] for k in order(values))
            records.setdefault(args.tag, []).append(row)
    for method, rows in records.items():
        output(method + suffix, rows, model=model_id, revision=revision, gpu=torch.cuda.get_device_name(),
               wall_seconds=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/1024**2,
               scope="Semantic scoring uses the shared lexical shortlist." if checkpoint != "qwen-reranker" else args.pool)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("lexical", "bge", "qwen-embedding", "rerank"))
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--pool", choices=("lexical", "bge-hybrid", "qwen-embedding-hybrid"), default="lexical")
    parser.add_argument("--tag", default="open-q0")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--supplemented", action="store_true")
    args = parser.parse_args()
    dataset, docs = data_sources()
    if args.method == "lexical":
        lexical(dataset, docs, 50, 40, args.supplemented)
    else:
        gpu_ranking(args, dataset, docs)


if __name__ == "__main__":
    main()
