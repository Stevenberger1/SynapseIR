"""Prepare a larger document-disjoint ProCIS research pool without training it."""

from src.pilot import BM25, load, order, write


def main():
    source = load("data/raw/procis_milestone.json")
    prior = load("data/raw/procis_expanded_evaluation.json")
    held_out = {title for group in ("ordinary_prefixes","collective_challenge")
                for case in prior[group] for title in case["candidates"]}
    held_posts = {case["id"] for case in prior["ordinary_prefixes"]}
    wiki = {name:body[:10000] for name,body in source["wikipedia"].items() if name not in held_out}
    b = BM25(wiki)
    selected = []
    families = set()
    for r in source["train_prefixes"]:
        sid = r["post_id"]
        if sid in families or sid in held_posts:
            continue
        positives = sorted(set(r["positive_titles"]) & wiki.keys())
        if not positives:
            continue
        q = "\n".join(r["prefix"])
        negatives = [t for t in order(b.score(q)) if t not in positives][:3]
        selected.append({"id":sid,"query":q,"positives":positives,"unjudged_lexical_candidates":negatives})
        families.add(sid)
        if len(selected)==180:
            break
    write("data/raw/accuracy_procis_candidates.json",selected)
    write("experiments/accuracy/procis_broader_pool.json",{"prepared":len(selected),
          "eligible_article_families":len(wiki),"excluded_evaluation_articles":len(held_out),
          "distinct_positive_articles":len({p for r in selected for p in r["positives"]}),
          "status":"Weak original training prefixes. Lexical alternatives await annotation. No training executed."})


if __name__=="__main__":
    main()
