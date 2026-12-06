"""Run the prompted 4B reference and independent capability screen."""

import argparse
import time
from collections import Counter

from .evidence_context import choose_context
from .language_model import answer_token_ids
from .milestone_models import scores_artifact
from .pilot import load, write
from .qwen_dataset import PHASE
from .qwen_research import data_sources


def main():
    import torch
    import transformers as tr

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prompted", "nli"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose one GPU")
    dataset, docs = data_sources()
    started = time.perf_counter()
    model_id, rev = load("configs/models.json")["qwen-4b" if args.mode == "prompted" else "deberta-nli"]
    tok = tr.AutoTokenizer.from_pretrained(model_id, revision=rev, padding_side="left" if args.mode == "prompted" else "right")
    loader = tr.AutoModelForCausalLM if args.mode == "prompted" else tr.AutoModelForSequenceClassification
    model = loader.from_pretrained(model_id, revision=rev, dtype=torch.float16).cuda().eval()
    with torch.inference_mode():
        if args.mode == "prompted":
            yes_no = answer_token_ids(tok)
            cases = [case for cases in dataset["evaluation"].values() for case in cases]
            values = []
            for case in cases:
                query = case["queries"][0]
                ranked = {}
                for start in range(0, len(case["candidate_ids"]), 3):
                    ids = case["candidate_ids"][start:start + 3]
                    messages = []
                    for d in ids:
                        context = choose_context(docs[d], query, diversified=True, budget=3600)
                        messages.append([{"role": "user", "content":
                            "Does the documentation establish one compatible solution addressing every essential requirement? "
                            "Answer yes or no.\n\nDiscussion:\n" + query + "\n\nDocumentation:\n" + context}])
                    inputs = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                        enable_thinking=False, return_dict=True, return_tensors="pt", padding=True).to("cuda")
                    logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1].float()
                    scores = logits[:, yes_no["yes"]].logsumexp(1) - logits[:, yes_no["no"]].logsumexp(1)
                    ranked.update(zip(ids, scores.tolist(), strict=True))
                values.append(ranked)
            result = scores_artifact(cases, values)
        else:
            selected = {}
            for case in dataset["train"]:
                if case["generation"] == "positive_document_first":
                    continue
                for d, j in case["judgments"].items():
                    for key, cell in j["cells"].items():
                        selected.setdefault((d, key), cell["label"])
            records = []
            counts = Counter()
            for (doc, req), authored in sorted(selected.items()):
                text = dataset["requirements"][req]
                premise = choose_context(docs[doc], "Dana: " + text, diversified=True, budget=1300)
                hypothesis = "The documentation describes a solution that can " + text[0].lower() + text[1:]
                inputs = tok(premise, hypothesis, truncation="only_first", max_length=320, return_tensors="pt").to("cuda")
                logit = model(**inputs).logits[0].float()
                label = {"entailment": "supported", "neutral": "unknown", "contradiction": "contradicted"}[
                    model.config.id2label[int(logit.argmax())].lower()]
                counts[f"{authored}->{label}"] += 1
                records.append({"document": doc, "requirement": req, "source_profile": authored, "nli": label})
            result = {"cells": len(records), "confusion": counts, "predictions": records,
                      "status": "Independent automated screen, awaiting adjudication."}
    write(PHASE / f"{args.mode}_reference.json", {**result, "model": model_id, "revision": rev,
          "runtime_seconds": time.perf_counter() - started, "peak_allocated_mib": torch.cuda.max_memory_allocated()/1024**2,
          "gpu": torch.cuda.get_device_name()})
    print(f"Completed {args.mode} reference.", flush=True)


if __name__ == "__main__":
    main()
