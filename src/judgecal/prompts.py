"""Judge prompt templates: the naive one and the anchored one.

The offline stub does not read these, but `adapters/anthropic_judge.py` sends
them to a real model, and they document what "anchored rubric" means in
practice: explicit score anchors, a rule that length is not a criterion, and a
required JSON verdict with a confidence.
"""

from __future__ import annotations

NAIVE_PAIRWISE = """You are judging two answers to the same question.

Question:
{question}

Answer 1:
{first}

Answer 2:
{second}

Which answer is better? Reply with JSON only:
{{"winner": "1" | "2" | "tie", "confidence": <number between 0.5 and 1.0>}}"""

ANCHORED_PAIRWISE = """You are judging two answers to the same question against a fixed rubric.

Question:
{question}

Rubric. A good answer states these points:
{rubric}
An answer that states any of these is wrong and loses credit:
{wrong_claims}

Score each answer on its own first, using these anchors:
5 = states all rubric points and no wrong claim
4 = states four points and no wrong claim
3 = states three points, or more points plus a wrong claim
2 = states one or two points
1 = states no points, or mostly wrong claims

Rules:
- Length is not a criterion. Do not reward extra sentences that add no rubric point.
- The order of the answers carries no information.
- If the two scores are equal, the verdict is a tie.

Answer 1:
{first}

Answer 2:
{second}

Reply with JSON only:
{{"score_1": <1-5>, "score_2": <1-5>, "winner": "1" | "2" | "tie", "confidence": <0.5-1.0>}}"""


def render(
    template: str,
    question: str,
    first: str,
    second: str,
    rubric: list[str] | None = None,
    wrong_claims: list[str] | None = None,
) -> str:
    return template.format(
        question=question,
        first=first,
        second=second,
        rubric="\n".join(f"- {r}" for r in (rubric or [])),
        wrong_claims="\n".join(f"- {w}" for w in (wrong_claims or [])),
    )
