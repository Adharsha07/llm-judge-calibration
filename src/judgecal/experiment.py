"""Run the whole lab: measure the naive judge, apply each fix, compare to humans."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations

from .calibration import PlattScaler
from .dataset import Item, build_dataset, split
from .judge import JudgeConfig, PairVerdict, StubJudge, judge_single_order, judge_swap_average
from .metrics import (
    ReliabilityBin,
    agreement,
    bootstrap_ci,
    brier,
    cohen_kappa,
    expected_calibration_error,
    pearson,
    quadratic_weighted_kappa,
    reliability_bins,
)


@dataclass
class PairwiseResult:
    name: str
    calls_per_pair: int
    labels: list[str]
    confidences: list[float]
    agreement: float
    kappa: float
    vs_annotators: float  # mean agreement with each single annotator (compare with human-human)
    ci: tuple[float, float]
    picks_longer_on_traps: float
    ece: float
    brier: float
    decisive: int
    bins: list[ReliabilityBin] = field(default_factory=list)


@dataclass
class PositionResult:
    name: str
    flip_rate: float  # share of pairs whose verdict changes when the order is swapped
    first_slot_win_rate: float  # among decisive verdicts, share won by whatever sat first


@dataclass
class PointwiseResult:
    name: str
    qwk: float
    length_residual_corr: float  # corr(word count, judge score - human score)
    mean_residual: float


@dataclass
class LabReport:
    n_test: int
    n_calibration: int
    human_agreement: float
    human_kappa: float
    human_qwk: float
    gold_picks_longer_on_traps: float
    n_traps: int
    pairwise: list[PairwiseResult]
    position: list[PositionResult]
    pointwise: list[PointwiseResult]
    platt: PlattScaler


def verbosity_traps(items: list[Item]) -> list[Item]:
    """Pairs where the longer answer is clearly longer but not actually better."""
    out = []
    for it in items:
        long_, short = (it.a, it.b) if it.longer == "A" else (it.b, it.a)
        if long_.words - short.words >= 20 and long_.quality <= short.quality:
            out.append(it)
    return out


def _pairwise(
    name: str, calls: int, items: list[Item], verdicts: list[PairVerdict], conf: Callable[[PairVerdict], float]
) -> PairwiseResult:
    labels = [v.label for v in verdicts]
    gold = [it.gold for it in items]
    traps = {it.item_id for it in verbosity_traps(items)}
    trap_hits = [v.label == it.longer for it, v in zip(items, verdicts) if it.item_id in traps]
    decisive = [(conf(v), v.label == it.gold) for it, v in zip(items, verdicts) if v.label != "tie"]
    confs = [c for c, _ in decisive]
    oks = [ok for _, ok in decisive]
    return PairwiseResult(
        name=name,
        calls_per_pair=calls,
        labels=labels,
        confidences=[conf(v) for v in verdicts],
        agreement=agreement(labels, gold),
        kappa=cohen_kappa(labels, gold),
        vs_annotators=_vs_annotators(labels, items),
        ci=bootstrap_ci(labels, gold),
        picks_longer_on_traps=sum(trap_hits) / len(trap_hits) if trap_hits else 0.0,
        ece=expected_calibration_error(confs, oks),
        brier=brier(confs, oks) if confs else 0.0,
        decisive=len(decisive),
        bins=reliability_bins(confs, oks) if confs else [],
    )


def _vs_annotators(labels: list[str], items: list[Item]) -> float:
    n_ann = len(items[0].annotator_pairwise)
    per = [agreement(labels, [it.annotator_pairwise[k] for it in items]) for k in range(n_ann)]
    return sum(per) / n_ann


def _position(name: str, judge: StubJudge, items: list[Item]) -> PositionResult:
    flips = 0
    first_wins = decisive = 0
    for it in items:
        v1 = judge_single_order(judge, it, a_first=True)
        v2 = judge_single_order(judge, it, a_first=False)
        flips += v1.label != v2.label
        for v, first in ((v1, "A"), (v2, "B")):
            if v.label != "tie":
                decisive += 1
                first_wins += v.label == first
    return PositionResult(name, flips / len(items), first_wins / decisive if decisive else 0.0)


def _pointwise(name: str, judge: StubJudge, items: list[Item]) -> PointwiseResult:
    pred, gold, words, resid = [], [], [], []
    for it in items:
        for ans, g in ((it.a, it.gold_score_a), (it.b, it.gold_score_b)):
            s = judge.score(it, ans)
            pred.append(s)
            gold.append(g)
            words.append(float(ans.words))
            resid.append(float(s - g))
    return PointwiseResult(name, quadratic_weighted_kappa(pred, gold), pearson(words, resid), sum(resid) / len(resid))


def _human_ceiling(items: list[Item]) -> tuple[float, float, float]:
    """Mean pairwise agreement, kappa and QWK between the three annotators."""
    n_ann = len(items[0].annotator_pairwise)
    agrees, kappas, qwks = [], [], []
    for i, j in combinations(range(n_ann), 2):
        li = [it.annotator_pairwise[i] for it in items]
        lj = [it.annotator_pairwise[j] for it in items]
        agrees.append(agreement(li, lj))
        kappas.append(cohen_kappa(li, lj))
        si = [s for it in items for s in (it.annotator_scores_a[i], it.annotator_scores_b[i])]
        sj = [s for it in items for s in (it.annotator_scores_a[j], it.annotator_scores_b[j])]
        qwks.append(quadratic_weighted_kappa(si, sj))
    k = len(agrees)
    return sum(agrees) / k, sum(kappas) / k, sum(qwks) / k


def _raw_conf(v: PairVerdict) -> float:
    return v.confidence


def run_lab(n_items: int = 600, seed: int = 7) -> LabReport:
    items = build_dataset(n_items, seed)
    cal, test = split(items, "calibration"), split(items, "test")
    naive, anchored = StubJudge(JudgeConfig.naive()), StubJudge(JudgeConfig.anchored())

    # Fit the confidence fix on the calibration split only, then judge it on test.
    cal_verdicts = [judge_swap_average(anchored, it) for it in cal]
    cal_decisive = [(v.margin, v.label == it.gold) for it, v in zip(cal, cal_verdicts) if v.label != "tie"]
    platt = PlattScaler.fit([m for m, _ in cal_decisive], [ok for _, ok in cal_decisive])

    v_naive = [judge_single_order(naive, it) for it in test]
    v_swap = [judge_swap_average(naive, it) for it in test]
    v_anch = [judge_swap_average(anchored, it) for it in test]

    pairwise = [
        _pairwise("1. naive judge, one order", 1, test, v_naive, _raw_conf),
        _pairwise("2. + swap order and average", 2, test, v_swap, _raw_conf),
        _pairwise("3. + anchored rubric", 2, test, v_anch, _raw_conf),
        _pairwise("4. + calibrated confidence", 2, test, v_anch, lambda v: platt(v.margin)),
        _pairwise(
            "ablation: anchored rubric, one order",
            1,
            test,
            [judge_single_order(anchored, it) for it in test],
            _raw_conf,
        ),
    ]
    position = [_position("naive", naive, test), _position("anchored", anchored, test)]
    pointwise = [_pointwise("naive rubric", naive, test), _pointwise("anchored rubric", anchored, test)]
    h_agree, h_kappa, h_qwk = _human_ceiling(test)
    traps = verbosity_traps(test)
    gold_longer = sum(it.gold == it.longer for it in traps) / len(traps) if traps else 0.0
    return LabReport(
        n_test=len(test),
        n_calibration=len(cal),
        human_agreement=h_agree,
        human_kappa=h_kappa,
        human_qwk=h_qwk,
        gold_picks_longer_on_traps=gold_longer,
        n_traps=len(traps),
        pairwise=pairwise,
        position=position,
        pointwise=pointwise,
        platt=platt,
    )
