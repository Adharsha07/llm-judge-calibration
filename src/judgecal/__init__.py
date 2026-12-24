"""judgecal: measure and fix an LLM-as-judge against human labels, fully offline."""

from .dataset import Answer, Item, build_dataset
from .experiment import LabReport, run_lab
from .judge import JudgeConfig, StubJudge, judge_single_order, judge_swap_average

__all__ = [
    "Answer",
    "Item",
    "JudgeConfig",
    "LabReport",
    "StubJudge",
    "build_dataset",
    "judge_single_order",
    "judge_swap_average",
    "run_lab",
]
__version__ = "0.1.0"
