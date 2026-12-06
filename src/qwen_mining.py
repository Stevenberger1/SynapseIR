"""Plan matched training pairs from source judgments and pretrained scores."""

from collections import Counter
from itertools import combinations
from statistics import mean

from .pilot import order


def missing(case, doc):
    return tuple(sorted(r for r, cell in case["judgments"][doc]["cells"].items() if cell["label"] != "supported"))


def select(case, pretrained):
    positive = set(case["positive_ids"])
    lexical = order(case["baseline_scores"])
    negatives = [d for d in lexical if d not in positive]
    partial = [d for d in negatives if 0 < case["judgments"][d]["supported"] < len(case["requirements"])]
    if len(partial) < 2:
        return None
    ranks = {d: i for i, d in enumerate(order(pretrained))}
    budget = 2

    def strata(docs):
        return Counter((len(missing(case, d)), case["judgments"][d]["contradicted"]) for d in docs)

    control = partial[:budget]
    control_rank = mean(ranks[d] for d in control)
    feasible = [
        pair for pair in combinations(partial, budget)
        if strata(pair) == strata(control) and abs(mean(ranks[d] for d in pair) - control_rank) <= 1.5
    ]
    frequency = Counter(r for d in partial for r in missing(case, d))

    def spread(pair):
        exposure = Counter(r for d in pair for r in missing(case, d))
        return len(exposure), -sum(v * v for v in exposure.values())

    def choice_key(pair):
        return (*spread(pair), -abs(mean(ranks[d] for d in pair) - control_rank),
                sum(case["baseline_scores"][d] for d in pair))

    balanced = list(max(feasible, key=choice_key))
    inverse = max(feasible, key=lambda p: (sum(1 / frequency[r] for r in set().union(
        *(set(missing(case, d)) for d in p))), *choice_key(p)))
    greedy_pool = [pair for pair in feasible if control[0] in pair]
    greedy = max(greedy_pool, key=choice_key)
    # Keep shared candidates at the same position, so a reorder is not counted as a new pair.
    fixed = [d if d in balanced else None for d in control]
    replacements = iter(d for d in balanced if d not in control)
    balanced = [d if d is not None else next(replacements) for d in fixed]
    mined = [d for d in order(pretrained) if d not in positive][:budget]
    mined_partial = sorted(partial, key=ranks.__getitem__)[:budget]
    mined_rank = mean(ranks[d] for d in mined_partial)
    targeted = [pair for pair in combinations(partial, budget)
                if strata(pair) == strata(mined_partial) and mean(ranks[d] for d in pair) <= mined_rank + 1.5]
    positive_max = max(pretrained[d] for d in positive)
    diverse = max(targeted, key=lambda pair: (
        sum(pretrained[d] >= positive_max for d in pair), *spread(pair), sum(pretrained[d] for d in pair)
    ))
    shared = [d if d in diverse else None for d in mined]
    remaining = iter(sorted(set(diverse) - set(mined), key=ranks.__getitem__))
    diverse = [d if d is not None else next(remaining) for d in shared]
    return {"Q1": negatives[:budget], "Q2": control, "Q3": balanced,
            "Q4": mined, "Q5": diverse,
            "diagnostics": {"feasible_subsets": len(feasible), "greedy_seeded": greedy,
                            "q5_matches_q4_strata": strata(diverse) == strata(mined),
                            "q5_mean_rank_gap_from_q4": mean(ranks[d] for d in diverse) - mean(ranks[d] for d in mined),
                            "inverse_frequency": inverse, "rank": ranks,
                            "model_false_positive": any(ranks[n] < min(ranks[p] for p in positive)
                                                        for n in negatives)}}
