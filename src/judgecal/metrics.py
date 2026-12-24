"""Agreement, bias and calibration metrics. Standard library only."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


def agreement(pred: Sequence[str], gold: Sequence[str]) -> float:
    """Share of items where the judge's label equals the human label."""
    _check(pred, gold)
    return sum(p == g for p, g in zip(pred, gold)) / len(gold)


def cohen_kappa(pred: Sequence[str], gold: Sequence[str]) -> float:
    """Agreement corrected for the agreement two raters would reach by chance."""
    _check(pred, gold)
    n = len(gold)
    labels = sorted(set(pred) | set(gold))
    po = agreement(pred, gold)
    pe = sum((list(pred).count(lab) / n) * (list(gold).count(lab) / n) for lab in labels)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def quadratic_weighted_kappa(pred: Sequence[int], gold: Sequence[int], lo: int = 1, hi: int = 5) -> float:
    """Kappa for ordinal scores: being off by two points costs four times being off by one."""
    _check(pred, gold)
    k = hi - lo + 1
    obs = [[0.0] * k for _ in range(k)]
    for p, g in zip(pred, gold):
        obs[g - lo][p - lo] += 1
    n = len(gold)
    row = [sum(r) for r in obs]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * row[i] * col[j] / n
    return 1.0 if den == 0 else 1.0 - num / den


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    _check(x, y)
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Rank correlation, with ties given their average rank."""
    return pearson(_ranks(x), _ranks(y))


@dataclass(frozen=True)
class ReliabilityBin:
    lo: float
    hi: float
    count: int
    mean_confidence: float
    accuracy: float


def reliability_bins(confidence: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> list[ReliabilityBin]:
    """Group predictions by stated confidence and compare it with how often they were right."""
    _check(confidence, correct)
    bins: list[ReliabilityBin] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confidence) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idx:
            continue
        mc = sum(confidence[i] for i in idx) / len(idx)
        acc = sum(1 for i in idx if correct[i]) / len(idx)
        bins.append(ReliabilityBin(lo, hi, len(idx), mc, acc))
    return bins


def expected_calibration_error(confidence: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    """Average gap between stated confidence and accuracy, weighted by bin size. 0 is perfect."""
    if not confidence:
        return 0.0
    n = len(confidence)
    return sum(b.count / n * abs(b.mean_confidence - b.accuracy) for b in reliability_bins(confidence, correct, n_bins))


def brier(confidence: Sequence[float], correct: Sequence[bool]) -> float:
    """Mean squared error between stated confidence and the 0/1 outcome."""
    _check(confidence, correct)
    if not confidence:
        return 0.0
    return sum((c - float(ok)) ** 2 for c, ok in zip(confidence, correct)) / len(confidence)


def bootstrap_ci(
    pred: Sequence[str], gold: Sequence[str], n_boot: int = 1000, seed: int = 11, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap interval for agreement. Shows how much the number could move on another sample."""
    _check(pred, gold)
    rng = random.Random(seed)
    n = len(gold)
    hits = [p == g for p, g in zip(pred, gold)]
    stats = sorted(sum(hits[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = stats[int(alpha / 2 * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def _check(a: Sequence, b: Sequence) -> None:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    if len(a) == 0:
        raise ValueError("empty input")
