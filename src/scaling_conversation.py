"""Compare model-generated rewrites and stage-aware reranking on identical pools."""

import argparse
import json
import re
import time

from .evidence_context import choose_context, observed_queries
from .milestone_models import scores_artifact
from .pilot import load, tokens, write
from .pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids
from .qwen_research import data_sources, representation
from .scaling_retrieval import OUT

GENERATED = OUT / "generated_queries.json"


def decode_reply(reply):
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        data = json.loads(match[0]) if match else None
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    query, requirements = data.get("query"), data.get("requirements")
    if (not isinstance(query, str) or not query.strip() or not isinstance(requirements, list)
            or not 1 <= len(requirements) <= 8 or any(not isinstance(r, str) or not r.strip() for r in requirements)):
        return None
    return {"query": query.strip(), "requirements": [r.strip() for r in requirements]}


def stage_queries(topic, requirements, whole):
    if len(requirements) <= 3:
        return [whole]
    groups = []
    while len(requirements) > 3:
        size = 2 if len(requirements) == 4 else 3
        groups.append(" ".join([topic, *requirements[:size]]))
        requirements = requirements[size:]
    return [*groups, " ".join([topic, *requirements])]


def main():
    import torch
    import transformers as tr

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate", "rank"))
    parser.add_argument("--presentation", choices=("rewrite", "extract", "stage-sum", "observed-stage-sum"),
                        nargs="+", default=("rewrite", "extract", "stage-sum"))
    parser.add_argument("--turns", choices=("original", "revision"), default="original")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU")
    dataset, docs = data_sources()
    cases = [case for split in dataset["evaluation"].values() for case in split]
    revised = "\nAmir: Do we need to require network access too?\nDana: Leave network access out. The earlier technical requirements still apply."
    queries = [c["queries"][0] + (revised if args.turns == "revision" else "") for c in cases]
    artifact = GENERATED if args.turns == "original" else OUT / "generated_revision_queries.json"
    model_id, revision = load("configs/models.json")["qwen-generator" if args.mode == "generate" else "qwen-reranker"]
    begin = time.perf_counter()
    tok = tr.AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    model = tr.AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).cuda().eval()
    with torch.inference_mode():
        if args.mode == "generate":
            rows = {}
            for offset in range(0, len(cases), 8):
                messages = [[{"role": "user", "content": "Rewrite this technical conversation as a search query and list the "
                    "active essential requirements. Retain version, configuration and negative constraints. Exclude withdrawn "
                    "requests and logistics. Do not solve the task or name a new tool. Return only a JSON object with "
                    'a "query" string and a "requirements" array of strings.\n\n' + query}]
                    for query in queries[offset:offset+8]]
                inputs = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                          enable_thinking=False, padding=True, return_dict=True, return_tensors="pt").to("cuda")
                output = model.generate(**inputs, max_new_tokens=150, do_sample=False, pad_token_id=tok.pad_token_id)
                replies = tok.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                for case, reply in zip(cases[offset:offset+8], replies, strict=True):
                    rows[case["id"]] = {"parsed": decode_reply(reply), "response": reply}
            write(artifact, {"model": model_id, "revision": revision, "records": rows,
                  "runtime_seconds": time.perf_counter()-begin, "peak_mib": torch.cuda.max_memory_allocated()/1024**2})
            return

        generated = load(artifact)["records"] if any(p != "observed-stage-sum" for p in args.presentation) else {}
        yes, no = yes_no_ids(tok)
        for mode in args.presentation:
            raw, checks = [], []
            elapsed = time.perf_counter()
            for case, observed in zip(cases, queries, strict=True):
                topic, requests = observed_queries(observed)
                observed_canonical = representation(observed, "consolidated")[0]
                forms = [observed_canonical]
                record = generated.get(case["id"], {}).get("parsed")
                if mode == "observed-stage-sum":
                    forms = stage_queries(topic, requests, observed_canonical)
                elif record:
                    requirements = record["requirements"]
                    forms = {"rewrite": [record["query"]], "extract": [" ".join([topic, *requirements])],
                             "stage-sum": stage_queries(topic, requirements, record["query"])}[mode]
                ids = case["candidate_ids"]
                values = torch.zeros(len(ids), device="cuda")
                passages = [choose_context(docs[d], observed, diversified=True, budget=3600) for d in ids]
                for form in forms:
                    batch, _ = qwen_batch(tok, form, passages, 1024, RANK_INSTRUCTION)
                    logits = model(**batch.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
                    values += logits[:, yes] - logits[:, no]
                raw.append(dict(zip(ids, values.tolist(), strict=True)))
                observed_terms = set(tokens(" ".join(forms)))
                checks.append({"scenario": case["id"], "forms": len(forms), "parsed": bool(record),
                    "verbatim_requirement_proxy": sum(set(tokens(dataset["requirements"][r])) <= observed_terms
                                                      for r in case["requirements"]), "requirement_count": len(case["requirements"]),
                    "mentions_withdrawn_network_access": args.turns == "revision" and {"network", "access"} <= observed_terms})
            write(OUT / f"conversation-{mode}-{args.turns}.json", {**scores_artifact(cases, raw), "checks": checks,
                  "ranking_seconds": time.perf_counter()-elapsed, "peak_mib": torch.cuda.max_memory_allocated()/1024**2})


if __name__ == "__main__":
    main()
