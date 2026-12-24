"""Run the same pairwise protocol with a real Claude model as the judge.

Optional and never used by the tests or CI. Needs `pip install anthropic`,
an ANTHROPIC_API_KEY, and the model id in JUDGE_MODEL. Each pair costs one
call per order, so swap-and-average doubles the bill: sample before you run
it on a whole dataset.

    JUDGE_MODEL=<model id> python -m judgecal.adapters.anthropic_judge 5
"""

from __future__ import annotations

import json
import os
import sys

from ..dataset import Answer, Item, build_dataset
from ..prompts import ANCHORED_PAIRWISE, render


class AnthropicJudge:
    """Same compare() shape as StubJudge, backed by the Messages API."""

    def __init__(self, model: str | None = None, template: str = ANCHORED_PAIRWISE):
        import anthropic  # imported here so the package works without it

        self.model = model or os.environ["JUDGE_MODEL"]
        self.template = template
        self.client = anthropic.Anthropic()

    def compare(self, item: Item, first: Answer, second: Answer) -> tuple[str, float, float]:
        prompt = render(
            self.template,
            item.topic.question,
            first.text,
            second.text,
            rubric=[p.sentence for p in item.topic.points],
            wrong_claims=[w.sentence for w in item.topic.wrong_claims],
        )
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
        data = json.loads(text[text.find("{") : text.rfind("}") + 1])
        slot = {"1": "first", "2": "second"}.get(str(data.get("winner")), "tie")
        conf = float(data.get("confidence", 0.5))
        s1, s2 = data.get("score_1"), data.get("score_2")
        margin = float(s1) - float(s2) if s1 is not None and s2 is not None else 0.0
        return slot, margin, conf


def main(n: int) -> None:
    judge = AnthropicJudge()
    for it in build_dataset(n):
        s1, _, c1 = judge.compare(it, it.a, it.b)
        s2, _, c2 = judge.compare(it, it.b, it.a)
        print(f"{it.item_id}: A first -> {s1} ({c1:.2f}), B first -> {s2} ({c2:.2f}), gold {it.gold}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
