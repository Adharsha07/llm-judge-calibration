"""Fix overconfident judges by refitting their confidence on held-out human labels."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PlattScaler:
    """confidence = sigmoid(a * |margin| + b), fitted by logistic regression.

    The judge's margin keeps its ranking (bigger gap, more confident) but the
    mapping to a probability is learned from how often the judge was actually
    right on a calibration split.
    """

    a: float
    b: float

    def __call__(self, margin: float) -> float:
        z = self.a * abs(margin) + self.b
        return 1.0 / (1.0 + math.exp(-z))

    @classmethod
    def fit(cls, margins: Sequence[float], correct: Sequence[bool], iters: int = 50, l2: float = 1e-3) -> PlattScaler:
        """Newton's method on the log loss, with a little L2 so it stays finite on separable data."""
        if len(margins) != len(correct) or not margins:
            raise ValueError("need equal, non-empty margins and labels")
        xs = [abs(m) for m in margins]
        ys = [1.0 if c else 0.0 for c in correct]
        a, b = 1.0, 0.0
        for _ in range(iters):
            ga = gb = haa = hab = hbb = 0.0
            for x, y in zip(xs, ys):
                p = 1.0 / (1.0 + math.exp(-(a * x + b)))
                w = p * (1.0 - p)
                ga += (p - y) * x
                gb += p - y
                haa += w * x * x
                hab += w * x
                hbb += w
            ga += l2 * a
            haa += l2
            hbb += l2
            det = haa * hbb - hab * hab
            if abs(det) < 1e-12:
                break
            da = (hbb * ga - hab * gb) / det
            db = (haa * gb - hab * ga) / det
            a, b = a - da, b - db
            if abs(da) < 1e-9 and abs(db) < 1e-9:
                break
        return cls(a, b)


def isotonic_fit(scores: Sequence[float], outcomes: Sequence[bool]) -> list[tuple[float, float]]:
    """Pool-adjacent-violators: a non-decreasing step function from score to accuracy.

    Returns (upper_score, accuracy) steps; use `isotonic_predict` to apply.
    """
    if len(scores) != len(outcomes) or not scores:
        raise ValueError("need equal, non-empty scores and outcomes")
    pairs = sorted(zip(scores, (1.0 if o else 0.0 for o in outcomes)))
    blocks: list[list[float]] = []  # [sum_y, count, max_score]
    for s, y in pairs:
        blocks.append([y, 1.0, s])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            y2, c2, s2 = blocks.pop()
            blocks[-1][0] += y2
            blocks[-1][1] += c2
            blocks[-1][2] = s2
    return [(blk[2], blk[0] / blk[1]) for blk in blocks]


def isotonic_predict(steps: list[tuple[float, float]], score: float) -> float:
    for upper, acc in steps:
        if score <= upper:
            return acc
    return steps[-1][1]
