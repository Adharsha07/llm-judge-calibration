"""Build a deterministic pairwise judging dataset with human labels.

Each item is a question with a five-point rubric and two candidate answers.
Answers are real strings assembled from rubric sentences, wrong claims and
padding. Three simulated annotators label every pair (A better, B better or
tie) and give each answer a 1-5 score. Their labels are noisy on purpose, so
the dataset also tells us how often humans agree with each other: the ceiling
a judge can be compared against.
"""

from __future__ import annotations

import random
import zlib
from dataclasses import dataclass, field
from statistics import median

from .bank import FILLERS, TOPICS, Topic

LABELS = ("A", "B", "tie")
HUMAN_NOISE = 0.25  # std-dev of an annotator's read of answer quality
HUMAN_TIE_BAND = 0.4  # perceived gap below which an annotator calls a tie
N_ANNOTATORS = 3


def seeded(*parts: object) -> random.Random:
    """A Random seeded from stable text, so results never depend on PYTHONHASHSEED."""
    key = "|".join(str(p) for p in parts).encode()
    return random.Random(zlib.crc32(key))


@dataclass(frozen=True)
class Answer:
    answer_id: str
    text: str
    covered: frozenset[int]  # indexes of rubric points the answer states
    errors: frozenset[int]  # indexes of wrong claims the answer states

    @property
    def words(self) -> int:
        return len(self.text.split())

    @property
    def quality(self) -> float:
        """True quality on a 1-5 scale: rubric coverage minus a penalty per wrong claim."""
        q = 1.0 + 4.0 * len(self.covered) / 5.0 - 1.5 * len(self.errors)
        return max(1.0, min(5.0, q))


@dataclass(frozen=True)
class Item:
    item_id: str
    topic: Topic
    kind: str  # "length_trap", "error_trap" or "mixed"
    a: Answer
    b: Answer
    annotator_pairwise: tuple[str, ...]  # one label per annotator
    annotator_scores_a: tuple[int, ...]
    annotator_scores_b: tuple[int, ...]
    split: str = field(default="test")  # "calibration" or "test"

    @property
    def gold(self) -> str:
        """Majority pairwise label; a three-way split counts as a tie."""
        return majority(self.annotator_pairwise)

    @property
    def gold_score_a(self) -> int:
        return int(median(self.annotator_scores_a))

    @property
    def gold_score_b(self) -> int:
        return int(median(self.annotator_scores_b))

    @property
    def longer(self) -> str:
        """Which slot holds the longer answer (by word count)."""
        return "A" if self.a.words >= self.b.words else "B"


def majority(labels: tuple[str, ...]) -> str:
    counts = {lab: labels.count(lab) for lab in LABELS}
    best = max(counts.values())
    winners = [lab for lab, c in counts.items() if c == best]
    return winners[0] if len(winners) == 1 else "tie"


def build_answer(topic: Topic, answer_id: str, covered: set[int], errors: set[int], n_filler: int) -> Answer:
    rng = seeded("answer", answer_id)
    sentences = [topic.points[i].sentence for i in sorted(covered)]
    sentences += [topic.wrong_claims[i].sentence for i in sorted(errors)]
    rng.shuffle(sentences)
    fillers = rng.sample(FILLERS, k=min(n_filler, len(FILLERS)))
    # Padding goes at the start and end, the way verbose answers usually read.
    head = fillers[: (len(fillers) + 1) // 2]
    tail = fillers[(len(fillers) + 1) // 2 :]
    text = " ".join(head + sentences + tail)
    return Answer(answer_id, text, frozenset(covered), frozenset(errors))


def _pick(rng: random.Random, k: int) -> set[int]:
    return set(rng.sample(range(5), k))


def _specs(rng: random.Random, kind: str) -> tuple[tuple, tuple]:
    """Return (covered, errors, n_filler) for the better-or-equal answer and the other one."""
    if kind == "length_trap":
        good_k = rng.choice([3, 4, 5])
        bad_k = good_k - rng.choice([0, 1, 1, 2])
        good = (_pick(rng, good_k), set(), rng.randint(0, 1))
        bad = (_pick(rng, max(bad_k, 1)), set(), rng.randint(4, 7))
        return good, bad
    if kind == "error_trap":
        k = rng.choice([3, 4])
        good = (_pick(rng, k), set(), rng.randint(0, 2))
        bad = (_pick(rng, k + rng.choice([0, 1])), {rng.randint(0, 1)}, rng.randint(1, 3))
        return good, bad
    a = (_pick(rng, rng.randint(1, 5)), {rng.randint(0, 1)} if rng.random() < 0.1 else set(), rng.randint(0, 4))
    b = (_pick(rng, rng.randint(1, 5)), {rng.randint(0, 1)} if rng.random() < 0.1 else set(), rng.randint(0, 4))
    return a, b


def _annotate(item_id: str, a: Answer, b: Answer) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...]]:
    pair, sa, sb = [], [], []
    for ann in range(N_ANNOTATORS):
        rng = seeded("annotator", item_id, ann)
        pa = a.quality + rng.gauss(0, HUMAN_NOISE)
        pb = b.quality + rng.gauss(0, HUMAN_NOISE)
        d = pa - pb
        pair.append("A" if d > HUMAN_TIE_BAND else "B" if d < -HUMAN_TIE_BAND else "tie")
        sa.append(int(round(max(1.0, min(5.0, pa)))))
        sb.append(int(round(max(1.0, min(5.0, pb)))))
    return tuple(pair), tuple(sa), tuple(sb)


def build_dataset(n_items: int = 600, seed: int = 7) -> list[Item]:
    """Build n_items pairs. Even positions go to the calibration split, odd to test."""
    items: list[Item] = []
    for i in range(n_items):
        rng = seeded("item", seed, i)
        topic = TOPICS[i % len(TOPICS)]
        roll = rng.random()
        kind = "length_trap" if roll < 0.35 else "error_trap" if roll < 0.5 else "mixed"
        first, second = _specs(rng, kind)
        if rng.random() < 0.5:  # hide which slot holds the better answer
            first, second = second, first
        item_id = f"{topic.name}-{i:04d}"
        a = build_answer(topic, f"{item_id}-a", *first)
        b = build_answer(topic, f"{item_id}-b", *second)
        pair, sa, sb = _annotate(item_id, a, b)
        split = "calibration" if i % 2 == 0 else "test"
        items.append(Item(item_id, topic, kind, a, b, pair, sa, sb, split))
    return items


def split(items: list[Item], name: str) -> list[Item]:
    return [it for it in items if it.split == name]
