import pytest

from judgecal.bank import TOPICS
from judgecal.dataset import Answer, Item, build_answer
from judgecal.judge import (
    JudgeConfig,
    Perception,
    StubJudge,
    judge_single_order,
    judge_swap_average,
    judge_swap_consensus,
    perceive,
    raw_score,
)

TOPIC = TOPICS[3]
KWS = tuple(p.keyword for p in TOPIC.points)
WRONG = tuple(w.keyword for w in TOPIC.wrong_claims)


def make_item(a: Answer, b: Answer) -> Item:
    return Item("t-0", TOPIC, "mixed", a, b, ("A", "A", "A"), (3, 3, 3), (3, 3, 3))


def perfect_cfg(**kw):
    base = dict(name="perfect", length_weight=0.0, position_bonus=0.0, miss_rate=0.0, error_catch_rate=1.0)
    base.update(kw)
    return JudgeConfig(**base)


def test_presets():
    n, a = JudgeConfig.naive(), JudgeConfig.anchored()
    assert n.length_weight > 5 * a.length_weight
    assert n.position_bonus == a.position_bonus > 0


def test_perceive_counts_only_present_points():
    ans = build_answer(TOPIC, "p1", {0, 1}, {0}, 2)
    p = perceive(ans, KWS, WRONG, perfect_cfg())
    assert p.detected_points == 2
    assert p.detected_errors == 1
    assert p.words == ans.words


def test_perceive_never_invents_points():
    ans = build_answer(TOPIC, "p2", set(), set(), 5)
    p = perceive(ans, KWS, WRONG, JudgeConfig.naive())
    assert p.detected_points == 0 and p.detected_errors == 0


def test_miss_rate_one_sees_nothing():
    ans = build_answer(TOPIC, "p3", {0, 1, 2}, set(), 0)
    assert perceive(ans, KWS, WRONG, perfect_cfg(miss_rate=1.0)).detected_points == 0


def test_perceive_is_deterministic_per_answer():
    ans = build_answer(TOPIC, "p4", {0, 1, 2, 3, 4}, set(), 1)
    cfg = JudgeConfig.naive()
    assert perceive(ans, KWS, WRONG, cfg) == perceive(ans, KWS, WRONG, cfg)


def test_raw_score_rubric_part():
    cfg = perfect_cfg()
    assert raw_score(Perception(5, 0, 40), cfg) == pytest.approx(5.0)
    assert raw_score(Perception(0, 0, 40), cfg) == pytest.approx(1.0)
    assert raw_score(Perception(5, 1, 40), cfg) == pytest.approx(3.5)


def test_length_credit_is_capped():
    cfg = perfect_cfg(length_weight=1.0)
    assert raw_score(Perception(0, 0, 400), cfg) == pytest.approx(1.0 + 1.5)
    assert raw_score(Perception(0, 0, 0), cfg) == pytest.approx(1.0 - 0.5)


def test_naive_rewards_padding_more_than_anchored():
    lean = build_answer(TOPIC, "l", {0, 1, 2}, set(), 0)
    padded = build_answer(TOPIC, "l", {0, 1, 2}, set(), 7)
    item = make_item(lean, padded)
    naive, anch = StubJudge(JudgeConfig.naive()), StubJudge(JudgeConfig.anchored())
    gap_naive = naive._raw(item, padded) - naive._raw(item, lean)
    gap_anch = anch._raw(item, padded) - anch._raw(item, lean)
    assert gap_naive > 0.8
    assert abs(gap_anch) < 0.2


def test_pointwise_score_in_range():
    j = StubJudge(JudgeConfig.naive())
    for k in range(6):
        ans = build_answer(TOPIC, f"s{k}", set(range(k % 6)) if k < 6 else set(), {0} if k == 0 else set(), k)
        assert 1 <= j.score(make_item(ans, ans), ans) <= 5


def test_position_bonus_goes_to_first_slot():
    a = build_answer(TOPIC, "same", {0, 1}, set(), 0)
    item = make_item(a, a)
    j = StubJudge(perfect_cfg(position_bonus=0.5))
    slot, margin, _ = j.compare(item, a, a)
    assert margin == pytest.approx(0.5)
    assert slot == "first"


def test_identical_answers_tie_without_bias():
    a = build_answer(TOPIC, "same", {0, 1}, set(), 0)
    j = StubJudge(perfect_cfg())
    assert judge_single_order(j, make_item(a, a)).label == "tie"


def test_single_order_maps_back_to_a_b():
    good = build_answer(TOPIC, "g", {0, 1, 2, 3, 4}, set(), 0)
    bad = build_answer(TOPIC, "b", {0}, set(), 0)
    item = make_item(good, bad)
    j = StubJudge(perfect_cfg())
    v1 = judge_single_order(j, item, a_first=True)
    v2 = judge_single_order(j, item, a_first=False)
    assert v1.label == v2.label == "A"
    assert v1.margin == pytest.approx(v2.margin)


def test_position_bias_can_flip_a_close_call():
    a = build_answer(TOPIC, "a", {0, 1, 2}, set(), 0)
    b = build_answer(TOPIC, "b", {0, 1, 3}, set(), 1)
    item = make_item(a, b)
    j = StubJudge(perfect_cfg(position_bonus=0.6))
    assert judge_single_order(j, item, True).label == "A"
    assert judge_single_order(j, item, False).label == "B"


def test_swap_average_cancels_position_bonus_exactly():
    a = build_answer(TOPIC, "a", {0, 1, 2}, set(), 0)
    b = build_answer(TOPIC, "b", {0, 1}, set(), 4)
    item = make_item(a, b)
    for bonus in (0.0, 0.5, 2.0):
        j = StubJudge(JudgeConfig("x", length_weight=0.3, position_bonus=bonus))
        v = judge_swap_average(j, item)
        assert v.margin == pytest.approx(j._raw(item, a) - j._raw(item, b))


def test_swap_consensus_calls_tie_on_disagreement():
    a = build_answer(TOPIC, "a", {0, 1, 2}, set(), 0)
    b = build_answer(TOPIC, "b", {0, 1, 3}, set(), 1)
    j = StubJudge(perfect_cfg(position_bonus=0.6))
    v = judge_swap_consensus(j, make_item(a, b))
    assert v.label == "tie" and v.confidence == 0.5


def test_swap_consensus_keeps_agreed_verdict():
    good = build_answer(TOPIC, "g", {0, 1, 2, 3, 4}, set(), 0)
    bad = build_answer(TOPIC, "b", {0}, set(), 0)
    v = judge_swap_consensus(StubJudge(JudgeConfig.naive()), make_item(good, bad))
    assert v.label == "A"


@pytest.mark.parametrize("margin", [0.0, 0.1, 0.5, 1.0, 3.0])
def test_confidence_bounds(margin):
    c = StubJudge(JudgeConfig.naive()).confidence(margin)
    assert 0.5 <= c <= 1.0


def test_confidence_monotone_and_symmetric():
    j = StubJudge(JudgeConfig.naive())
    assert j.confidence(0.2) < j.confidence(0.8) < j.confidence(2.0)
    assert j.confidence(-0.8) == j.confidence(0.8)


def test_tie_band():
    j = StubJudge(JudgeConfig.naive())
    assert j._label(0.1, "A", "B") == "tie"
    assert j._label(0.3, "A", "B") == "A"
    assert j._label(-0.3, "A", "B") == "B"


def test_wrong_claim_lowers_score():
    clean = build_answer(TOPIC, "c", {0, 1, 2}, set(), 0)
    wrong = build_answer(TOPIC, "c", {0, 1, 2}, {0}, 0)
    j = StubJudge(perfect_cfg())
    item = make_item(clean, wrong)
    assert j._raw(item, clean) - j._raw(item, wrong) == pytest.approx(1.5)
