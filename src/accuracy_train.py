"""Matched compact and 4B LoRA experiments over a family-disjoint challenge."""

import argparse
import hashlib
import math
import random
import time
from collections import Counter, defaultdict
from statistics import mean

from .evidence_context import choose_context
from .optimization_data import flips
from .optimization_rank import objective
from .pilot import ROOT, load, order, write
from .pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids
from .qwen_research import data_sources, representation

OUT = "experiments/accuracy"


def verify_separation(training, evaluation, docs):
    """Reject overlapping candidate IDs, source URLs, or recorded document families."""
    def candidates(cases):
        return {doc_id for case in cases for doc_id in case["candidate_ids"]}

    train_ids, eval_ids = candidates(training), candidates(evaluation)
    for field in ("url", "family"):
        before = {docs[doc_id][field] for doc_id in train_ids if docs[doc_id].get(field)}
        after = {docs[doc_id][field] for doc_id in eval_ids if docs[doc_id].get(field)}
        if before & after:
            raise ValueError(f"Challenge overlaps technical training by {field}")
    if train_ids & eval_ids:
        raise ValueError("A challenge document entered training")


def inputs(extended=False):
    data = load("data/raw/accuracy_extended_technical.json" if extended else "data/raw/accuracy_technical.json")
    _, docs = data_sources("diverse")
    docs.update({d["id"]: d for d in load("data/raw/accuracy_documents.json")})
    if extended:
        docs.update({d["id"]:d for d in load("data/raw/accuracy_extended_documents.json")})
    evaluation = data["evaluation"]["unseen_api_families"]
    sqlite = load("data/optimization/sqlite_challenge.json")["cases"]
    sqlite_docs = {d["id"]: d for d in load("data/raw/optimization_sqlite_docs.json")}
    docs.update(sqlite_docs)
    verify_separation(data["train"], [*evaluation, *sqlite], docs)
    return data, docs, [("api", row) for row in evaluation] + [("sqlite", row) for row in sqlite]


def family_order(rows, seed):
    buckets = defaultdict(list)
    rng = random.Random(seed)
    for case in sorted(rows, key=lambda r:r["id"]):
        buckets[case.get("family") or case["topic"]].append(case)
    keys = sorted(buckets)
    rng.shuffle(keys)
    for family in keys:
        rng.shuffle(buckets[family])
    return [buckets[f][i] for i in range(max(map(len,buckets.values()))) for f in keys if i<len(buckets[f])]


def targets(case, candidate, clean):
    if candidate in case["positive_ids"]:
        return 1., 1.
    judgment = case["judgments"][candidate]
    if judgment["contradicted"] or judgment["supported"] == len(case["requirements"]):
        return 0., 1.
    evidence = judgment["supported"] / len(case["requirements"])
    unknown = any(cell["label"] == "unknown" for cell in judgment["cells"].values())
    return .6*evidence, .25 if clean and unknown else 1.


def summary(rows):
    answerable = [r for r in rows if r["answerable"]]
    rejected = [r for r in rows if not r["answerable"]]
    return {"cases": len(rows), "answerable": len(answerable), "full_at_one":sum(r["full_at_one"] for r in answerable),
            "hit_at_five":sum(r["hit_at_five"] for r in answerable),
            "coverage_at_one":mean(r["coverage_at_one"] for r in rows if r["coverage_at_one"] is not None)
                              if any(r["coverage_at_one"] is not None for r in rows) else None,
            "contradictions_at_one":sum(r["contradiction_at_one"] for r in rows),
            "no_answer_cases":len(rejected), "no_answer_false_accepts":sum(r["accept_at_zero"] for r in rejected),
            "ndcg_at_10":mean(r["ndcg_at_10"] for r in answerable) if answerable else None,
            "partial_ranking_accuracy":mean(r["partial_accuracy"] for r in rows if r["partial_accuracy"] is not None)
                                       if any(r["partial_accuracy"] is not None for r in rows) else None}


def main():
    import torch
    import torch.nn.functional as F
    import transformers as tr

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("qwen-reranker","qwen-reranker-4b"), default="qwen-reranker")
    ap.add_argument("--method", choices=("baseline","conventional","graded","cleaned"), default="baseline")
    ap.add_argument("--source", choices=("technical","previous","external","mixed","ordinary","flip","flip-mixed"), default="technical")
    ap.add_argument("--precision", choices=("bf16","nf4"), default="bf16")
    ap.add_argument("--groups", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cohort", type=int, default=159)
    ap.add_argument("--legacy-slice", type=int, default=0)
    ap.add_argument("--open-pool")
    ap.add_argument("--authored", action="store_true")
    ap.add_argument("--extended", action="store_true")
    ap.add_argument("--adapter")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if torch.cuda.device_count()!=1 or args.groups<1 or not 1<=args.epochs<=3 or not args.tag.replace("-","").isalnum():
        ap.error("Use one GPU, a short training schedule, and a plain output tag")
    path = f"{OUT}/{args.tag}.json"
    if (ROOT/path).exists():
        ap.error("Choose a fresh tag")
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    data, docs, dev = inputs(args.extended)
    if args.authored:
        docs.update({d["id"]:d for d in load("data/raw/accuracy_authored_documents.json")})
        dev = [("pandas",row) for row in load("data/accuracy/authored_challenge.json")["cases"]]
        verify_separation(data["train"], [row for _, row in dev], docs)
    if args.legacy_slice:
        for group, rows in data["evaluation"].items():
            if group != "unseen_api_families":
                dev.extend((group,row) for row in rows[:args.legacy_slice])
    model_id, revision = load("configs/models.json")[args.model]
    tok = tr.AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    kwargs = {"dtype":torch.bfloat16}
    if args.precision == "nf4":
        kwargs.update(quantization_config=tr.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                      bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True), device_map={"":0})
    net = tr.AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **kwargs)
    if args.precision=="bf16":
        net.cuda()
    if args.adapter:
        if args.method != "baseline":
            ap.error("Adapter evaluation expects baseline mode")
        from peft import PeftModel
        net = PeftModel.from_pretrained(net,ROOT/args.adapter)
    net.eval()
    yes,no = yes_no_ids(tok)

    def scores(model, query, contexts):
        batch, _ = qwen_batch(tok, query, contexts, 512, RANK_INSTRUCTION)
        result = model(**batch.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
        return result[:,yes]-result[:,no]

    def passages(case, ids):
        return [choose_context(docs[d], case["queries"][0], diversified=True, budget=1600) for d in ids]

    @torch.inference_mode()
    def evaluate(model):
        model.eval()
        rows = []
        for family,case in dev:
            ids = case["candidate_ids"]
            q, = representation(case["queries"][0],"consolidated")
            contexts = passages(case,ids)
            vals = torch.cat([scores(model,q,contexts[i:i+2]) for i in range(0,len(ids),2)])
            raw = dict(zip(ids,vals.tolist(),strict=True))
            rankings = order(raw)
            labels = case.get("judgments",{}).get(rankings[0])
            positives = set(case["positive_ids"])
            partial = [d for d,j in case.get("judgments",{}).items() if not j["joint"] and j["supported"]]
            dcg = sum(1/math.log2(i+2) for i,d in enumerate(rankings[:10]) if d in positives)
            normalizer = sum(1/math.log2(i+2) for i in range(min(10,len(positives))))
            rows.append({"scenario":case["id"],"family":family,"ranking":rankings,"scores":raw,
                "answerable":bool(positives),"full_at_one":rankings[0] in positives,"hit_at_five":bool(positives&set(rankings[:5])),
                "coverage_at_one":labels["supported"]/len(case["requirements"]) if labels else None,
                "contradiction_at_one":bool(labels and labels["contradicted"]),
                "ndcg_at_10":dcg/normalizer if normalizer else None,
                "partial_accuracy":mean(raw[p]>raw[n] for p in positives for n in partial) if positives and partial else None,
                "accept_at_zero":raw[rankings[0]]>0})
        return {"summary":summary(rows), "groups":{f:summary([r for r in rows if r["family"]==f]) for f in sorted({r["family"] for r in rows})},
                "predictions":rows}

    info = {"config":vars(args),"checkpoint":[model_id,revision],"gpu":torch.cuda.get_device_name()}
    if args.open_pool:
        from .optimization_retrieval import corpus
        from .scaling_retrieval import make_result, metrics, version_alias
        parents, hashes = corpus()
        aliases = {version_alias(u) for u in parents}
        artifact = load(f"{OUT}/{args.open_pool}.json")
        pools = {r["scenario"]:r["urls"][:10] for r in artifact["predictions"]}
        legacy = [("api_within", c) for c in data["evaluation"]["within_scikit_learn"][:6]] + [
                   ("unseen_kubernetes",c) for c in data["evaluation"]["unseen_kubernetes"][:10]]
        rows = []
        with torch.inference_mode():
            for label, case in legacy:
                ids = pools[case["id"]]
                observed = case["queries"][0]
                q, = representation(observed,"consolidated")
                contexts = [choose_context({"title":parents[u][0]["title"],
                    "text":"\n\n".join(r["text"] for r in parents[u])},observed,diversified=True,budget=1600) for u in ids]
                values = torch.cat([scores(net,q,contexts[i:i+2]) for i in range(0,len(ids),2)]).tolist()
                raw = dict(zip(ids,values,strict=True))
                rows.append(make_result(case,docs,order(raw),set(parents),label,aliases))
                rows[-1]["scores"] = raw
        write(path,{**info,"summary":metrics(rows),"predictions":rows,"seconds":time.perf_counter()-start,
                    "peak_mib":torch.cuda.max_memory_allocated()/2**20,"corpus_sha256":hashes})
        return
    if args.method == "baseline":
        output = evaluate(net)
        write(path,{**info,**output,"seconds":time.perf_counter()-start,"peak_mib":torch.cuda.max_memory_allocated()/2**20})
        return

    from peft import LoraConfig, PeftModel, get_peft_model
    train = data["train"]
    previous = [row for row in train if row["generation"]!="runtime_api_contract"]
    universe = family_order(previous if args.source=="previous" else train,42)[:args.cohort]
    rng = random.Random(args.seed)
    chosen = family_order(universe,args.seed)[:args.groups]
    schedule = []
    paired = args.source in {"ordinary","flip","flip-mixed"}
    if paired:
        groups = flips(previous,data["requirements"])
        eligible = {r["id"]:r for r in previous}
        confirmed = [r for r in groups if r["contains_explicit_contradiction"]]
        candidates = [r for r in groups if not r["contains_explicit_contradiction"]]
        rng.shuffle(confirmed)
        rng.shuffle(candidates)
        selected = (confirmed+candidates)[:args.groups//2]
        rows = [(eligible[sid],obs,negative,(args.source=="flip" or args.source=="flip-mixed" and j%2==0))
                for j, group in enumerate(selected) for sid,obs,negative in
                zip(group["source_cases"],group["queries"],reversed(group["reversing_docs"]),strict=True)]
    else:
        rows = [(case,case["queries"][0],None,False) for case in chosen]
    if args.source=="external":
        rows = []
    if args.source=="mixed":
        rows = rows[:args.groups//2]
    for case, edit, reversed_doc, use_flip in rows:
        observed = edit if use_flip else case["queries"][0]
        q, = representation(observed,"consolidated")
        negatives = [d for d in order(case["baseline_scores"]) if d not in case["positive_ids"]]
        if len(negatives)<2:
            continue
        near = [d for d in negatives if case["judgments"][d]["supported"]]
        hard = reversed_doc if use_flip else (negatives if args.method=="conventional" else near or negatives)[0]
        second = next(d for d in negatives if d!=hard)
        ids = [*sorted(case["positive_ids"])[:2],hard,second]
        grades,weights = zip(*(targets(case,d,args.method=="cleaned") for d in ids),strict=True)
        schedule.append((case["id"],q,passages({**case,"queries":[observed]},ids),grades,weights,ids,use_flip))
    if args.source in {"external","mixed"}:
        external = load("data/raw/accuracy_external.json")
        count = args.groups-len(schedule)
        for row in rng.sample(external,count):
            q, = representation(row["query"],"consolidated")
            schedule.append((row["id"],q,[t[:1600] for t in row["texts"]],(1.,0.),(1.,1.),["external-positive","external-negative"],False))
    if not schedule:
        raise ValueError("Empty training schedule")
    if args.precision=="nf4":
        from peft import prepare_model_for_kbit_training
        net = prepare_model_for_kbit_training(net, use_gradient_checkpointing=False)
    net = get_peft_model(net,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"]))
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=3e-5)
    rng.shuffle(schedule)
    monitor = schedule[0]
    with torch.no_grad():
        before = torch.cat([scores(net,monitor[1],[c]) for c in monitor[2]]).tolist()
    checkpoints = []
    for epoch in range(args.epochs):
        net.train()
        losses,gradient = [],0.
        begin = time.perf_counter()
        for _,q,contexts,grades,weights,_,_ in schedule:
            # Recompute one document at a time for the exact listwise gradient, bounding activation memory.
            with torch.no_grad():
                cached = torch.cat([scores(net,q,[c]) for c in contexts])
            cached.requires_grad_(True)
            grades,weights = cached.new_tensor(grades),cached.new_tensor(weights)
            if args.method=="conventional":
                loss = objective(F,cached,grades,"pair")
            else:
                target = grades*weights
                loss = -((target/target.sum())*F.log_softmax(cached+weights.log(),dim=0)).sum()
            partials, = torch.autograd.grad(loss,cached)
            optimizer.zero_grad(set_to_none=True)
            for ctx,partial in zip(contexts,partials,strict=True):
                scores(net,q,[ctx]).backward(partial.detach().reshape(1))
            gradient = max(gradient,torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item())
            optimizer.step()
            losses.append(loss.item())
        if gradient<=0:
            raise RuntimeError("No adapter gradients")
        training_secs = time.perf_counter()-begin
        net.eval()
        weights = ROOT/"data/raw/accuracy_adapters"/args.tag/str(epoch+1)
        net.save_pretrained(weights)
        with torch.no_grad():
            after = torch.cat([scores(net,monitor[1],[c]) for c in monitor[2]]).tolist()
        if epoch+1 == args.epochs:
            net = PeftModel.from_pretrained(net.unload(),weights).eval()
            with torch.no_grad():
                reloaded = torch.cat([scores(net,monitor[1],[c]) for c in monitor[2]]).tolist()
            torch.testing.assert_close(torch.tensor(after),torch.tensor(reloaded),atol=.12,rtol=.02)
        report = evaluate(net)
        checkpoints.append({**report,"epoch":epoch+1,"loss":mean(losses),"gradient_norm":gradient,"training_seconds":training_secs,
                            "monitor_before":before,"monitor_after":after,"weights":weights.relative_to(ROOT).as_posix(),
                            "sha256":hashlib.sha256((weights/"adapter_model.safetensors").read_bytes()).hexdigest()})
        write(path,{**info,"checkpoints":checkpoints,"schedule":[[sid,ids,flip] for sid,_,_,_,_,ids,flip in schedule],
                    "exposures":sum(len(r[5]) for r in schedule),"seconds":time.perf_counter()-start,
                    "peak_mib":torch.cuda.max_memory_allocated()/2**20})
        print(args.tag,epoch+1,report["summary"],flush=True)


if __name__ == "__main__":
    main()
