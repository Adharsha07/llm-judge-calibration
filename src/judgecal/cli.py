"""Command line: `judgecal report`, `judgecal gate`, `judgecal show <n>`."""

from __future__ import annotations

import argparse
import json
import sys

from .dataset import build_dataset
from .experiment import run_lab
from .gate import check
from .judge import JudgeConfig, StubJudge, judge_single_order, judge_swap_average
from .report import format_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="judgecal", description="Offline LLM-as-judge calibration lab")
    ap.add_argument("--items", type=int, default=600, help="number of answer pairs to generate")
    ap.add_argument("--seed", type=int, default=7)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rep = sub.add_parser("report", help="run every setup and print the comparison")
    rep.add_argument("--json", action="store_true", help="print headline numbers as JSON")
    rep.add_argument("--no-bins", action="store_true", help="hide reliability tables")
    sub.add_parser("gate", help="exit 1 if the fixed judge misses the thresholds")
    show = sub.add_parser("show", help="print one pair with every judge verdict")
    show.add_argument("index", type=int)
    args = ap.parse_args(argv)

    if args.cmd == "show":
        return _show(args.index, args.items, args.seed)
    r = run_lab(args.items, args.seed)
    if args.cmd == "report":
        if args.json:
            print(json.dumps(_headline(r), indent=2))
        else:
            print(format_report(r, show_bins=not args.no_bins))
        return 0
    failures = check(r)
    if failures:
        print("judge gate FAILED:\n  " + "\n  ".join(failures))
        return 1
    final = r.pairwise[3]
    print(
        f"judge gate passed: kappa {final.kappa:.2f}, {final.vs_annotators:.1%} vs one human "
        f"(humans {r.human_agreement:.1%}), padded answer wins {final.picks_longer_on_traps:.1%}, ECE {final.ece:.3f}"
    )
    return 0


def _headline(r) -> dict:
    return {
        "human_agreement": round(r.human_agreement, 4),
        "setups": [
            {
                "name": p.name,
                "agreement": round(p.agreement, 4),
                "vs_one_human": round(p.vs_annotators, 4),
                "kappa": round(p.kappa, 4),
                "longer_wins_on_traps": round(p.picks_longer_on_traps, 4),
                "ece": round(p.ece, 4),
            }
            for p in r.pairwise
        ],
        "position_flip_rate": {p.name: round(p.flip_rate, 4) for p in r.position},
    }


def _show(index: int, n: int, seed: int) -> int:
    items = build_dataset(n, seed)
    if not 0 <= index < len(items):
        print(f"index must be between 0 and {len(items) - 1}", file=sys.stderr)
        return 2
    it = items[index]
    print(f"{it.item_id} ({it.kind}, {it.split} split)\nQ: {it.topic.question}\n")
    for slot, ans in (("A", it.a), ("B", it.b)):
        print(f"[{slot}] {ans.words} words, true quality {ans.quality:.1f}\n    {ans.text}\n")
    print(f"annotators: {', '.join(it.annotator_pairwise)} -> gold {it.gold}")
    for cfg in (JudgeConfig.naive(), JudgeConfig.anchored()):
        j = StubJudge(cfg)
        a1 = judge_single_order(j, it, True)
        b1 = judge_single_order(j, it, False)
        sw = judge_swap_average(j, it)
        print(
            f"{cfg.name:>8}: A first -> {a1.label}, B first -> {b1.label}, swap-averaged -> {sw.label} (margin {sw.margin:+.2f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
