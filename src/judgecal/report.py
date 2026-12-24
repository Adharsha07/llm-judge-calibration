"""Turn a LabReport into the plain-text tables the CLI prints."""

from __future__ import annotations

from .experiment import LabReport


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def format_report(r: LabReport, show_bins: bool = True) -> str:
    out: list[str] = []
    out.append(f"LLM-as-judge calibration lab: {r.n_test} test pairs, {r.n_calibration} calibration pairs")
    out.append("")
    out.append("Human ceiling (3 annotators, mean of each pair of annotators):")
    out.append(
        f"  pairwise agreement {_pct(r.human_agreement)} | kappa {r.human_kappa:.2f} | 1-5 score QWK {r.human_qwk:.2f}"
    )
    out.append("")
    out.append("Pairwise verdicts vs human labels (test split)")
    head = f"  {'setup':<38} {'calls':>5} {'vs gold':>8} {'vs 1 human':>10} {'kappa':>6} {'95% CI':>15} {'longer wins*':>12} {'ECE':>6}"
    out.append(head)
    out.append("  " + "-" * (len(head) - 2))
    for p in r.pairwise:
        ci = f"{100 * p.ci[0]:.0f}-{100 * p.ci[1]:.0f}%"
        out.append(
            f"  {p.name:<38} {p.calls_per_pair:>5} {_pct(p.agreement):>8} {_pct(p.vs_annotators):>10} "
            f"{p.kappa:>6.2f} {ci:>15} {_pct(p.picks_longer_on_traps):>12} {p.ece:>6.3f}"
        )
    out.append(
        f"  * {r.n_traps} verbosity traps: the longer answer is 20+ words longer but not better. "
        f"Humans picked it {_pct(r.gold_picks_longer_on_traps).strip()} of the time."
    )
    out.append("")
    out.append("Position bias (same judge, pair asked in both orders)")
    for p in r.position:
        out.append(
            f"  {p.name:<10} verdict flips on {_pct(p.flip_rate).strip()} of pairs; "
            f"first slot wins {_pct(p.first_slot_win_rate).strip()} of decisive calls (50% = no bias)"
        )
    out.append("")
    out.append("Pointwise 1-5 scores vs human median score")
    for p in r.pointwise:
        out.append(
            f"  {p.name:<16} QWK {p.qwk:.2f} | corr(length, judge minus human) {p.length_residual_corr:+.2f} | "
            f"mean gap {p.mean_residual:+.2f}"
        )
    out.append("")
    out.append(
        f"Calibration fix: confidence = sigmoid({r.platt.a:.2f} * |margin| {r.platt.b:+.2f}), fitted on the calibration split"
    )
    if show_bins:
        for p in (r.pairwise[2], r.pairwise[3]):
            out.append(f"  reliability, {p.name.split('. ', 1)[-1]} (stated confidence -> actual accuracy):")
            for b in p.bins:
                out.append(
                    f"    {b.lo:.1f}-{b.hi:.1f}  n={b.count:>3}  said {_pct(b.mean_confidence)}  was right {_pct(b.accuracy)}"
                )
    return "\n".join(out)
