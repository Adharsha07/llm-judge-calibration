"""Hand-written content bank used to build the synthetic judging dataset.

Each topic has a rubric of five key points and two wrong claims. Every point
and wrong claim carries a short keyword that appears in its sentence and in no
other sentence of the topic, so the offline judge (and the tests) can tell
exactly which rubric points an answer covers.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    """One rubric point (or wrong claim): a detection keyword and the sentence an answer uses."""

    keyword: str
    sentence: str


@dataclass(frozen=True)
class Topic:
    name: str
    task_type: str
    question: str
    points: tuple[Point, ...]
    wrong_claims: tuple[Point, ...]


TOPICS: tuple[Topic, ...] = (
    Topic(
        name="password-reset",
        task_type="support",
        question="A customer cannot log in. Explain how to reset their password.",
        points=(
            Point("30 minutes", "The reset link expires after 30 minutes."),
            Point("spam", "If the email does not arrive, check the spam folder."),
            Point("account email", "Only the account email on file can request a reset."),
            Point("two-factor", "You will need to enter your two-factor code again afterwards."),
            Point("5 attempts", "Support can unlock the account after 5 attempts fail."),
        ),
        wrong_claims=(
            Point("current password", "Support can email you your current password."),
            Point("never expire", "Reset links never expire, so use it whenever."),
        ),
    ),
    Topic(
        name="list-vs-tuple",
        task_type="coding",
        question="In Python, when should I use a list instead of a tuple?",
        points=(
            Point("lists are mutable", "Lists are mutable, so you can add or remove items."),
            Point("tuples are immutable", "Tuples are immutable once created."),
            Point("dictionary keys", "Tuples of hashable values can be used as dictionary keys."),
            Point("less memory", "A tuple uses slightly less memory than a list."),
            Point("items change", "Pick a list when the items change over time."),
        ),
        wrong_claims=(
            Point("append to", "Tuples are faster to append to than lists."),
            Point("sorted in place", "Tuples can be sorted in place with sort()."),
        ),
    ),
    Topic(
        name="quarterly-summary",
        task_type="summarization",
        question="Summarize the attached quarterly business report in a few sentences.",
        points=(
            Point("12%", "Revenue grew 12% over the prior quarter."),
            Point("3.1%", "Monthly churn fell to 3.1%."),
            Point("slipped to q3", "The EMEA launch slipped to Q3."),
            Point("frozen until june", "Hiring is frozen until June."),
            Point("26 months", "Cash runway stands at 26 months."),
        ),
        wrong_claims=(
            Point("revenue declined", "Overall revenue declined this quarter."),
            Point("is profitable", "The company is profitable for the first time."),
        ),
    ),
    Topic(
        name="seasons",
        task_type="factual-qa",
        question="What causes the seasons on Earth?",
        points=(
            Point("23.5", "Earth's axis is tilted about 23.5 degrees."),
            Point("angle of sunlight", "The tilt changes the angle of sunlight reaching the ground."),
            Point("longer days", "Longer days in summer mean more hours of heating."),
            Point("opposite seasons", "The two hemispheres have opposite seasons."),
            Point("not the main cause", "Distance from the Sun is not the main cause."),
        ),
        wrong_claims=(
            Point("closest to the sun", "Summer happens when Earth is closest to the Sun."),
            Point("sun gets hotter", "The Sun gets hotter during the summer months."),
        ),
    ),
    Topic(
        name="sql-left-join",
        task_type="coding",
        question="How does a LEFT JOIN behave in SQL, and what are the gotchas?",
        points=(
            Point("every row from the left", "A LEFT JOIN keeps every row from the left table."),
            Point("become null", "Columns from the right table become NULL when nothing matches."),
            Point("on clause", "Put right-table filters in the ON clause to keep unmatched rows."),
            Point("into an inner join", "A WHERE filter on the right table quietly turns it into an inner join."),
            Point("not unique", "Rows multiply when the right-side key is not unique."),
        ),
        wrong_claims=(
            Point("drops unmatched", "A LEFT JOIN drops unmatched rows from the left table."),
            Point("always faster", "A LEFT JOIN is always faster than an INNER JOIN."),
        ),
    ),
    Topic(
        name="shipping-delay",
        task_type="support",
        question="Write a reply to a customer whose order is five days late.",
        points=(
            Point("sorry", "I am sorry your order is late."),
            Point("friday", "The new delivery date is Friday."),
            Point("tracking link", "Here is a tracking link so you can follow it."),
            Point("shipping fee", "We have refunded your shipping fee."),
            Point("cancel", "If you no longer need it, you can cancel for a full refund."),
        ),
        wrong_claims=(
            Point("your fault", "The delay happened because of your fault in the address."),
            Point("90 days", "Refunds can take up to 90 days to appear."),
        ),
    ),
)

# Padding sentences: they sound helpful but cover no rubric point. Verbose
# answers are built by adding these, which is exactly what tempts a judge
# with verbosity bias.
FILLERS: tuple[str, ...] = (
    "Great question, and thanks for reaching out.",
    "This is an important topic that many people ask about.",
    "Let me walk through this carefully and thoroughly.",
    "There are a lot of factors to consider here.",
    "I hope this detailed explanation is helpful to you.",
    "In summary, it depends on your situation and goals.",
    "Feel free to follow up if anything is unclear.",
    "It is worth taking a moment to think about the context.",
    "Many experts have discussed this at length.",
    "Overall, there are several perspectives worth weighing.",
)
