"""Generate discussions and search queries, or score documents via a chat model."""

import argparse
import re
import time

from .pilot import BM25, RUN, conversation, evaluate, get_pilot, load, order, summarize, write
from .pretrained import yes_no_ids

TURN = re.compile(r"^\s*(?:[-*]\s+)?(Dana|Amir|Noa|Lior)\s*:\s*(.+)$", re.I)
DIALOGUE_TOKEN_LIMIT = 512


def parse_turns(output):
    lines = [line for line in output.splitlines() if line.strip()]
    turns = [TURN.fullmatch(line) for line in lines]
    if not 5 <= len(turns) <= 9 or any(turn is None for turn in turns):
        return None
    if len({turn[1].casefold() for turn in turns}) < 3:
        return None
    return [{"speaker": turn[1].capitalize(), "text": turn[2].strip()} for turn in turns]


def parse_subqueries(raw):
    parts = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip() for line in raw.splitlines()]
    parts = list(dict.fromkeys(line for line in parts if line))
    return parts if 2 <= len(parts) <= 5 and all(4 <= len(p.split()) <= 32 for p in parts) else []


def dialogue_issues(raw, positive_titles, vocabulary):
    """Flag structure and visible answer leakage before independent semantic review."""
    if parse_turns(raw) is None:
        return ["invalid_turn_format"]

    def words(text):
        separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
        return " ".join(re.findall(r"[a-z0-9]+", separated.casefold()))

    allowed = f" {words(vocabulary)} "
    spoken = f" {words(raw)} "
    leaks = set()
    for title in positive_titles:
        name = words(title)
        short_name = name.removesuffix(" classifier").removesuffix(" regressor")
        for alias in (name, short_name):
            if alias and f" {alias} " in spoken and f" {alias} " not in allowed:
                leaks.add(alias)
    return [f"mentions_positive:{alias}" for alias in sorted(leaks)]


def answer_token_ids(tokenizer):
    """Collect distinct single-token spellings of each binary answer."""
    groups = {}
    for answer in ("yes", "no"):
        ids = set()
        for spelling in (answer, answer.capitalize(), answer.upper()):
            for prefix in ("", " "):
                encoded = tokenizer.encode(prefix + spelling, add_special_tokens=False)
                if len(encoded) == 1 and tokenizer.decode(encoded).strip().casefold() == answer:
                    ids.add(encoded[0])
        if not ids:
            raise ValueError(f"Tokenizer has no single-token spelling of {answer!r}")
        groups[answer] = sorted(ids)
    if set(groups["yes"]) & set(groups["no"]):
        raise ValueError("Yes/no token groups overlap")
    return groups


def make_dialogue_prompt(topic, needs):
    return (
        "Write six short, natural workplace chat messages about an unresolved technical decision. "
        "Use at least three of the speakers Dana, Amir, Noa, and Lior. Start each line with the speaker's "
        "actual first name, followed by a colon and their complete message. Use one message per line. "
        "Output only those six lines, without a heading, examples, bullets, or placeholders.\n\n"
        "The speakers are gathering requirements before anyone proposes an answer. Include every listed "
        "requirement through questions and clarifications. Do not propose or name a solution, algorithm, "
        "estimator, API, index type, product, or document. A technology already in the situation may be "
        "mentioned as context. Never claim that a solution satisfies a requirement, and do not invent new "
        "requirements or facts. End with a request for documentation or a recap of the needs.\n\n"
        f"Situation: {topic}\nRequirements:\n- " + "\n- ".join(needs)
    )


def main():
    import torch
    import transformers

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("qwen-generator", "qwen-4b"), default="qwen-4b")
    parser.add_argument("--scenarios", type=int, default=2)
    parser.add_argument("--scenario", action="append", help="Select development scenario IDs.")
    parser.add_argument("--rank", action="store_true")
    parser.add_argument("--rank-scenarios", type=int, help="Limit scoring to the first N selected dialogues.")
    parser.add_argument("--skip-search", action="store_true", help="Skip query rewriting and decomposition.")
    args = parser.parse_args()
    if args.scenarios < 1 or torch.cuda.device_count() != 1:
        parser.error("Choose a positive scenario count and expose one GPU")
    if args.rank_scenarios is not None and (not args.rank or args.rank_scenarios < 1):
        parser.error("--rank-scenarios requires --rank and a positive value")
    config, docs, scenarios, judgments = get_pilot()
    if args.scenario:
        requested = set(args.scenario)
        if requested - {s["id"] for s in scenarios}:
            parser.error("unknown scenario ID")
        scenarios = [s for s in scenarios if s["id"] in requested]
    torch.manual_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model_id, revision = load("configs/models.json")[args.model]
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16,
    ).cuda().eval()
    answer_ids = answer_token_ids(tokenizer) if args.rank else {}
    lowercase_ids = dict(zip(("yes", "no"), yes_no_ids(tokenizer))) if args.rank else {}
    pools = load(RUN / "candidates.json")
    index = BM25({doc_id: doc["title"] + "\n" + doc["text"] for doc_id, doc in docs.items()})

    def encode(prompt):
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                              add_generation_prompt=True, enable_thinking=False,
                                              return_tensors="pt", return_dict=True).to("cuda")

    @torch.inference_mode()
    def generate(prompt, limit):
        batch = encode(prompt)
        output = model.generate(**batch, do_sample=False, max_new_tokens=limit)
        tokens = output[0, batch.input_ids.shape[-1]:].tolist()
        eos = model.generation_config.eos_token_id
        stops = eos if isinstance(eos, list) else [eos]
        truncated = len(tokens) == limit and tokens[-1] not in stops
        return tokenizer.decode(tokens, skip_special_tokens=True).strip(), len(tokens), truncated

    outputs, predictions = {}, []
    for index_in_run, scenario in enumerate(scenarios[:args.scenarios]):
        sid = scenario["id"]
        query = conversation(scenario, "multi")
        needs = [config["requirements"][r] for r in scenario["requires"]]
        record = outputs[sid] = {}
        if args.model == "qwen-4b":
            prompt = make_dialogue_prompt(scenario["topic"], needs)
            raw, generated_tokens, truncated = generate(prompt, DIALOGUE_TOKEN_LIMIT)
            positive_titles = [docs[d]["title"] for d, j in judgments[sid].items() if j["joint"]]
            issues = dialogue_issues(raw, positive_titles, scenario["topic"] + " " + " ".join(needs))
            if truncated:
                issues.append("generation_hit_token_limit")
            record.update(dialogue_prompt=prompt, dialogue_raw=raw, dialogue=parse_turns(raw),
                          dialogue_issues=issues, dialogue_generated_tokens=generated_tokens,
                          dialogue_token_limit=DIALOGUE_TOKEN_LIMIT, semantically_reviewed=False)
        rewrite = ""
        if not args.skip_search:
            rewrite_prompt = (
                "Rewrite the discussion as one precise web search query. Preserve all requirements. "
                "Output the query only.\n\n" + query
            )
            rewrite, _, _ = generate(rewrite_prompt, 70)
            decomposition_prompt = (
                "Extract 2–5 distinct, self-contained technical search queries covering the requirements "
                "in this discussion. Use one short query per line and no commentary.\n\n" + query
            )
            subquery_raw, _, _ = generate(decomposition_prompt, 120)
            record.update(rewrite_prompt=rewrite_prompt, rewrite=rewrite, decomposition_prompt=decomposition_prompt,
                          subquery_raw=subquery_raw, subqueries=parse_subqueries(subquery_raw))
        if rewrite and "\n" not in rewrite and len(rewrite.split()) <= 48:
            start = time.perf_counter()
            scores = index.score(rewrite)
            ranking = order(scores)[:config["pool_size"]]
            predictions.append({"method": "bm25-generated-rewrite", "variant": "multi", "scenario": sid,
                                "scores": scores, "ranking": ranking, "elapsed_ms": (time.perf_counter() - start) * 1000,
                                "metrics": evaluate(ranking, judgments[sid])})
        if args.rank and (args.rank_scenarios is None or index_in_run < args.rank_scenarios):
            start = time.perf_counter()
            scores, lowercase_scores, binary_trace = {}, {}, {}
            with torch.inference_mode():
                for candidate in pools[sid]:
                    passage = docs[candidate]["text"]
                    prompt = (
                        "Answer yes or no. Does the documentation establish one compatible solution meeting "
                        "every essential requirement in the discussion? Unknown evidence is insufficient.\n"
                        f"Discussion:\n{query}\n\nOfficial documentation:\n{passage}\n\nAnswer:"
                    )
                    logits = model(**encode(prompt), logits_to_keep=1, use_cache=False).logits[0, -1].float()
                    yes_mass = logits[answer_ids["yes"]].logsumexp(dim=0)
                    no_mass = logits[answer_ids["no"]].logsumexp(dim=0)
                    scores[candidate] = (yes_mass - no_mass).item()
                    lowercase_scores[candidate] = (logits[lowercase_ids["yes"]] - logits[lowercase_ids["no"]]).item()
                    binary_trace[candidate] = {
                        "top_token": tokenizer.decode([logits.argmax().item()]),
                        **{answer: {tokenizer.decode([i]): logits[i].item() for i in ids}
                           for answer, ids in answer_ids.items()},
                    }
            ranking = order(scores)
            record["binary_trace"] = binary_trace
            record["lowercase_only_scores"] = lowercase_scores
            record["lowercase_only_ranking"] = order(lowercase_scores)
            predictions.append({"method": "direct-chat-prompt", "variant": "multi", "scenario": sid,
                                "ranking": ranking, "scores": scores, "elapsed_ms": (time.perf_counter() - start) * 1000,
                                "metrics": evaluate(ranking, judgments[sid])})
        print(f"Generated artifacts for {sid}", flush=True)
    filename = f"language_model_{args.model}_followup.json"
    write(RUN / filename, {"model": model_id, "revision": revision, "scenarios": outputs,
                          "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                          "transformers": transformers.__version__, "seed": config["seed"],
                          "runtime_seconds": time.perf_counter() - started,
                          "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                          "answer_token_ids": answer_ids,
                          "metrics": summarize(predictions), "predictions": predictions})


if __name__ == "__main__":
    main()
