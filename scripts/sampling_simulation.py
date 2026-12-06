"""Illustrate the intervention on deliberately imbalanced artificial candidates."""

import random
from collections import Counter

from src.milestone import OUT
from src.pilot import select_negatives, write


def main():
    rng = random.Random(42)
    exposure = {strategy: Counter() for strategy in ("N2", "N3")}
    requirements = ("R1", "R2", "R3", "R4")
    for _ in range(100):
        failures = dict(enumerate(["R1"] * 6 + ["R2", "R3", "R4"]))
        scores = {d: rng.random() for d in failures}
        judgments = {
            d: {"joint": False, "supported": 3, "contradicted": 0, "same_domain": True,
                "cells": {r: {"label": "unknown" if r == fail else "supported"} for r in requirements}}
            for d, fail in failures.items()
        }
        result = select_negatives(judgments, scores, 4, 42)
        for strategy, total in exposure.items():
            total.update(failures[d] for d in result[strategy])
    write(OUT / "sampling_simulation.json", {"seed": 42, "scenarios": 100, "candidates_per_scenario": 9,
          "selected_per_scenario": 4, "pool_failures": {"R1": 6, "R2": 1, "R3": 1, "R4": 1},
          "ranking_proxy": "Independent seeded uniform scores. No real documents or model training.",
          "exposure": exposure})


if __name__ == "__main__":
    main()
