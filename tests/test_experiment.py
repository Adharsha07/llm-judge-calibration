import pytest

from judgecal.dataset import split
from judgecal.experiment import verbosity_traps
from judgecal.gate import GateThresholds, check
from judgecal.report import format_report


def test_split_sizes(lab):
    assert lab.n_test == 300 and lab.n_calibration == 300


def test_five_setups_in_order(lab):
    names = [p.name for p in lab.pairwise]
    assert names[0].startswith("1.") and names[3].startswith("4.") and names[4].startswith("ablation")


def test_calls_per_pair(lab):
    assert [p.calls_per_pair for p in lab.pairwise] == [1, 2, 2, 2, 1]


def test_naive_judge_is_far_from_humans(lab):
    assert lab.pairwise[0].agreement < lab.human_agreement - 0.15


def test_each_fix_helps(lab):
    a = [p.agreement for p in lab.pairwise]
    assert a[0] < a[1] < a[2]


def test_anchoring_kills_verbosity_bias(lab):
    assert lab.pairwise[0].picks_longer_on_traps > 0.35
    assert lab.pairwise[2].picks_longer_on_traps < 0.15


def test_humans_rarely_pick_padded_answer(lab):
    assert lab.gold_picks_longer_on_traps < 0.05
    assert lab.n_traps > 50


def test_swap_is_needed_on_top_of_anchoring(lab):
    ablation, full = lab.pairwise[4], lab.pairwise[2]
    assert ablation.agreement < full.agreement - 0.05


def test_position_bias_is_real(lab):
    for p in lab.position:
        assert p.flip_rate > 0.2
        assert p.first_slot_win_rate > 0.58


def test_calibration_fix_reduces_ece_without_changing_labels(lab):
    raw, cal = lab.pairwise[2], lab.pairwise[3]
    assert raw.labels == cal.labels
    assert cal.ece < raw.ece
    assert cal.brier < raw.brier


def test_naive_judge_is_overconfident(lab):
    p = lab.pairwise[0]
    assert p.ece > 0.2


def test_final_judge_is_near_human_level(lab):
    final = lab.pairwise[3]
    assert lab.human_agreement - final.vs_annotators < 0.05


def test_ci_brackets_agreement(lab):
    for p in lab.pairwise:
        assert p.ci[0] <= p.agreement <= p.ci[1]


def test_human_ceiling_sane(lab):
    assert 0.6 < lab.human_agreement < 0.95
    assert 0.4 < lab.human_kappa < 0.9
    assert lab.human_qwk > 0.8


def test_pointwise_length_bias(lab):
    naive, anch = lab.pointwise
    assert naive.length_residual_corr > 0.4
    assert abs(anch.length_residual_corr) < 0.15
    assert anch.qwk >= naive.qwk


def test_verbosity_traps_definition(items):
    traps = verbosity_traps(split(items, "test"))
    for it in traps:
        long_, short = (it.a, it.b) if it.longer == "A" else (it.b, it.a)
        assert long_.words - short.words >= 20
        assert long_.quality <= short.quality


def test_gate_passes(lab):
    assert check(lab) == []


def test_gate_fails_with_strict_thresholds(lab):
    failures = check(lab, GateThresholds(min_kappa=0.99, max_gap_to_humans=-1, max_longer_wins=0.0, max_ece=0.0))
    assert len(failures) == 4


def test_report_mentions_every_setup(lab):
    text = format_report(lab)
    for p in lab.pairwise:
        assert p.name in text
    assert "Human ceiling" in text and "reliability" in text


def test_report_without_bins(lab):
    assert "reliability" not in format_report(lab, show_bins=False)


@pytest.mark.parametrize("seed", [3, 11])
def test_story_holds_on_other_seeds(seed):
    from judgecal.experiment import run_lab

    r = run_lab(400, seed)
    a = [p.agreement for p in r.pairwise]
    assert a[0] < a[2]
    assert r.pairwise[3].ece < r.pairwise[2].ece + 0.02
    assert r.pairwise[2].picks_longer_on_traps < r.pairwise[0].picks_longer_on_traps
