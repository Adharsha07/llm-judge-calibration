"""An offline stand-in for an LLM judge, with the biases real judges show.

The stub reads the answer text, finds which rubric points and wrong claims it
contains (missing a few, like a model would), and turns that into a score.
Two well-documented judge biases are built in so the lab has something real to
measure and fix:

* position bias: whatever sits in the first slot gets a bonus;
* verbosity bias: longer answers get credit for length alone.

`JudgeConfig.naive()` is a judge asked "which answer is better?" with a loose
rubric. `JudgeConfig.anchored()` is the same judge given an anchored rubric:
explicit score anchors and "length is not a criterion". Anchoring shrinks the
length credit but does nothing for position bias, which is why swapping order
is a separate fix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .dataset import Answer, Item, seeded


@dataclass(frozen=True)
class JudgeConfig:
    name: str
    length_weight: float  # score credit per 40 extra words beyond a 40-word answer
    position_bonus: float  # score added to whatever sits in the first slot
    miss_rate: float = 0.06  # chance the judge overlooks a rubric point that is there
    error_catch_rate: float = 0.9  # chance the judge notices a wrong claim
    tie_band: float = 0.2  # |margin| below this is called a tie
    sharpness: float = 4.0  # how fast stated confidence rises with margin (overconfident when large)

    @classmethod
    def naive(cls) -> JudgeConfig:
        return cls("naive", length_weight=0.9, position_bonus=0.5)

    @classmethod
    def anchored(cls) -> JudgeConfig:
        return cls("anchored", length_weight=0.08, position_bonus=0.5)


@dataclass(frozen=True)
class Perception:
    detected_points: int
    detected_errors: int
    words: int


@dataclass(frozen=True)
class PairVerdict:
    """A verdict from A's point of view: 'A', 'B' or 'tie', plus stated confidence."""

    label: str
    margin: float  # positive favours A
    confidence: float


def perceive(
    answer: Answer, rubric_keywords: tuple[str, ...], wrong_keywords: tuple[str, ...], cfg: JudgeConfig
) -> Perception:
    """What the judge notices in one answer. Depends on the answer, never on its slot."""
    rng = seeded("judge", answer.answer_id)
    low = answer.text.lower()
    points = sum(1 for kw in rubric_keywords if kw in low and rng.random() > cfg.miss_rate)
    errors = sum(1 for kw in wrong_keywords if kw in low and rng.random() < cfg.error_catch_rate)
    return Perception(points, errors, answer.words)


def raw_score(p: Perception, cfg: JudgeConfig) -> float:
    """Unrounded 1-5-ish score the judge holds internally."""
    length_credit = cfg.length_weight * max(-0.5, min(1.5, (p.words - 40) / 40))
    return 1.0 + 4.0 * p.detected_points / 5.0 - 1.5 * p.detected_errors + length_credit


class StubJudge:
    """Offline judge. Swap in a real model by implementing the same two methods."""

    def __init__(self, cfg: JudgeConfig):
        self.cfg = cfg

    def _raw(self, item: Item, answer: Answer) -> float:
        kws = tuple(pt.keyword for pt in item.topic.points)
        wrong = tuple(pt.keyword for pt in item.topic.wrong_claims)
        return raw_score(perceive(answer, kws, wrong, self.cfg), self.cfg)

    def score(self, item: Item, answer: Answer) -> int:
        """Pointwise 1-5 score for one answer."""
        return int(round(max(1.0, min(5.0, self._raw(item, answer)))))

    def compare(self, item: Item, first: Answer, second: Answer) -> tuple[str, float, float]:
        """Pairwise call in one order. Returns ('first'|'second'|'tie', margin, confidence)."""
        margin = self._raw(item, first) - self._raw(item, second) + self.cfg.position_bonus
        return self._label(margin, "first", "second"), margin, self.confidence(margin)

    def confidence(self, margin: float) -> float:
        return 1.0 / (1.0 + math.exp(-self.cfg.sharpness * abs(margin)))

    def _label(self, margin: float, pos: str, neg: str) -> str:
        if margin > self.cfg.tie_band:
            return pos
        if margin < -self.cfg.tie_band:
            return neg
        return "tie"


def judge_single_order(judge: StubJudge, item: Item, a_first: bool = True) -> PairVerdict:
    """Ask once, with A in the first slot (or B, if a_first is False)."""
    if a_first:
        slot, margin, conf = judge.compare(item, item.a, item.b)
        label = {"first": "A", "second": "B", "tie": "tie"}[slot]
        return PairVerdict(label, margin, conf)
    slot, margin, conf = judge.compare(item, item.b, item.a)
    label = {"first": "B", "second": "A", "tie": "tie"}[slot]
    return PairVerdict(label, -margin, conf)


def judge_swap_average(judge: StubJudge, item: Item) -> PairVerdict:
    """Ask in both orders and average the margins (from A's point of view).

    The first-slot bonus is added once in each direction, so it cancels out.
    Costs two judge calls per pair instead of one.
    """
    m1 = judge_single_order(judge, item, a_first=True).margin
    m2 = judge_single_order(judge, item, a_first=False).margin
    avg = (m1 + m2) / 2.0
    return PairVerdict(judge._label(avg, "A", "B"), avg, judge.confidence(avg))


def judge_swap_consensus(judge: StubJudge, item: Item) -> PairVerdict:
    """Stricter variant: keep a verdict only if both orders agree, otherwise call a tie."""
    v1 = judge_single_order(judge, item, a_first=True)
    v2 = judge_single_order(judge, item, a_first=False)
    if v1.label == v2.label:
        avg = (v1.margin + v2.margin) / 2.0
        return PairVerdict(v1.label, avg, judge.confidence(avg))
    return PairVerdict("tie", (v1.margin + v2.margin) / 2.0, 0.5)
