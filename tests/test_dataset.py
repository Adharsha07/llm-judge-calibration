import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from judgecal.bank import TOPICS
from judgecal.dataset import Answer, build_answer, build_dataset, majority, seeded, split

SRC = str(Path(__file__).resolve().parents[1] / "src")


def test_default_size_and_splits(items):
    assert len(items) == 600
    assert len(split(items, "calibration")) == 300
    assert len(split(items, "test")) == 300


def test_split_alternates(items):
    assert items[0].split == "calibration"
    assert items[1].split == "test"


def test_deterministic():
    a = build_dataset(40, seed=3)
    b = build_dataset(40, seed=3)
    assert [(i.a.text, i.b.text, i.annotator_pairwise) for i in a] == [
        (i.a.text, i.b.text, i.annotator_pairwise) for i in b
    ]


def test_seed_changes_data():
    assert [i.a.text for i in build_dataset(20, 1)] != [i.a.text for i in build_dataset(20, 2)]


def test_independent_of_hash_seed():
    code = "from judgecal.dataset import build_dataset; print(sum(len(i.a.text) for i in build_dataset(30)))"
    outs = set()
    for hs in ("0", "123"):
        env = {**os.environ, "PYTHONHASHSEED": hs, "PYTHONPATH": SRC}
        outs.add(
            subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
        )
    assert len(outs) == 1


def test_seeded_is_stable():
    assert seeded("x", 1).random() == seeded("x", 1).random()
    assert seeded("x", 1).random() != seeded("x", 2).random()


@pytest.mark.parametrize(
    "labels,expected",
    [
        (("A", "A", "B"), "A"),
        (("B", "tie", "B"), "B"),
        (("tie", "tie", "A"), "tie"),
        (("A", "B", "tie"), "tie"),
        (("A", "A", "A"), "A"),
    ],
)
def test_majority(labels, expected):
    assert majority(labels) == expected


def test_quality_formula():
    full = Answer("x", "", frozenset(range(5)), frozenset())
    assert full.quality == 5.0
    none = Answer("y", "", frozenset(), frozenset())
    assert none.quality == 1.0
    three_err = Answer("z", "", frozenset({0, 1, 2}), frozenset({0}))
    assert three_err.quality == pytest.approx(1 + 4 * 3 / 5 - 1.5)


def test_quality_is_clipped():
    bad = Answer("w", "", frozenset({0}), frozenset({0, 1}))
    assert bad.quality == 1.0


def test_build_answer_text_contains_only_covered_points():
    t = TOPICS[0]
    ans = build_answer(t, "t-1", {0, 2}, {1}, n_filler=3)
    low = ans.text.lower()
    for i, p in enumerate(t.points):
        assert (p.keyword in low) == (i in {0, 2})
    assert t.wrong_claims[1].keyword in low
    assert t.wrong_claims[0].keyword not in low


def test_filler_makes_answer_longer():
    t = TOPICS[1]
    short = build_answer(t, "s", {0, 1, 2}, set(), 0)
    long_ = build_answer(t, "s", {0, 1, 2}, set(), 6)
    assert long_.words > short.words + 30


def test_word_count():
    assert Answer("x", "one two three", frozenset(), frozenset()).words == 3


def test_all_three_kinds_present(items):
    kinds = Counter(i.kind for i in items)
    assert set(kinds) == {"length_trap", "error_trap", "mixed"}
    assert kinds["mixed"] > kinds["error_trap"]


def test_gold_includes_ties_and_both_sides(items):
    gold = Counter(i.gold for i in items)
    assert gold["A"] > 100 and gold["B"] > 100 and gold["tie"] > 30


def test_better_answer_not_always_in_slot_a(items):
    better_a = sum(i.a.quality > i.b.quality for i in items)
    better_b = sum(i.b.quality > i.a.quality for i in items)
    assert abs(better_a - better_b) < 0.2 * len(items)


def test_length_traps_usually_pad_the_weaker_answer(items):
    pairs = []
    for it in items:
        if it.kind == "length_trap" and it.a.quality != it.b.quality:
            weak, strong = (it.a, it.b) if it.a.quality < it.b.quality else (it.b, it.a)
            pairs.append(weak.words > strong.words)
    assert sum(pairs) / len(pairs) > 0.9


def test_annotator_scores_in_range(items):
    for it in items[:100]:
        for s in it.annotator_scores_a + it.annotator_scores_b:
            assert 1 <= s <= 5
        assert len(it.annotator_pairwise) == 3


def test_gold_tracks_true_quality(items):
    clear = [i for i in items if abs(i.a.quality - i.b.quality) >= 1.6]
    right = sum(i.gold == ("A" if i.a.quality > i.b.quality else "B") for i in clear)
    assert right / len(clear) > 0.95


def test_longer_property(items):
    for it in items[:50]:
        assert it.longer == ("A" if it.a.words >= it.b.words else "B")


def test_topics_rotate(items):
    assert [i.topic.name for i in items[:6]] == [t.name for t in TOPICS]
