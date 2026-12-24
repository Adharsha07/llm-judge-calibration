"""A CI gate: fail the build if the fixed judge drifts away from the humans."""

from __future__ import annotations

from dataclasses import dataclass

from .experiment import LabReport


@dataclass(frozen=True)
class GateThresholds:
    min_kappa: float = 0.60  # chance-corrected agreement with the human majority
    max_gap_to_humans: float = 0.05  # judge-vs-annotator may trail human-vs-human by at most this
    max_longer_wins: float = 0.15  # share of verbosity traps where the judge picks the padded answer
    max_ece: float = 0.08  # calibration error of the stated confidence


def check(r: LabReport, t: GateThresholds | None = None) -> list[str]:
    """Return a list of failures for the final setup (empty list means pass)."""
    t = t or GateThresholds()
    final = r.pairwise[3]
    failures = []
    if final.kappa < t.min_kappa:
        failures.append(f"kappa {final.kappa:.2f} < {t.min_kappa:.2f}")
    gap = r.human_agreement - final.vs_annotators
    if gap > t.max_gap_to_humans:
        failures.append(f"judge trails humans by {gap:.3f} > {t.max_gap_to_humans:.3f}")
    if final.picks_longer_on_traps > t.max_longer_wins:
        failures.append(f"picks padded answer on {final.picks_longer_on_traps:.1%} of traps > {t.max_longer_wins:.0%}")
    if final.ece > t.max_ece:
        failures.append(f"ECE {final.ece:.3f} > {t.max_ece:.3f}")
    return failures
