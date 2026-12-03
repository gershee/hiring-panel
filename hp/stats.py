"""Confidence-interval helpers, stdlib only."""
from __future__ import annotations

import math
import random
from statistics import mean


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (lo, hi); (0, 1) if n == 0."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean_ci(xs: list[float], iters: int = 4000, alpha: float = 0.05, seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean. Degenerate (all-equal or n<2) samples return (mean, mean)."""
    if not xs:
        return (float("nan"), float("nan"))
    if len(xs) < 2 or len(set(xs)) == 1:
        m = mean(xs)
        return (m, m)
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(mean(rng.choices(xs, k=n)) for _ in range(iters))
    return (means[int(alpha / 2 * iters)], means[int((1 - alpha / 2) * iters) - 1])


def summarize(judgments: list[dict]) -> dict:
    """Summary stats for a set of valid judgments."""
    n = len(judgments)
    if n == 0:
        return {"n": 0, "advance_k": 0, "advance_rate": None, "advance_ci": (None, None),
                "mean_score": None, "score_ci": (None, None), "sd_score": None}
    k = sum(1 for j in judgments if j["advance"] == "yes")
    scores = [j["score"] for j in judgments]
    lo, hi = wilson(k, n)
    slo, shi = bootstrap_mean_ci(scores)
    m = mean(scores)
    sd = math.sqrt(sum((s - m) ** 2 for s in scores) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "advance_k": k, "advance_rate": k / n, "advance_ci": (lo, hi),
            "mean_score": m, "score_ci": (slo, shi), "sd_score": sd}


def fmt_rate(s: dict) -> str:
    if not s["n"]:
        return "n/a"
    return f"{s['advance_rate']*100:.0f}% [{s['advance_ci'][0]*100:.0f}-{s['advance_ci'][1]*100:.0f}] ({s['advance_k']}/{s['n']})"


def fmt_score(s: dict) -> str:
    if not s["n"]:
        return "n/a"
    return f"{s['mean_score']:.1f} [{s['score_ci'][0]:.1f}-{s['score_ci'][1]:.1f}]"
