from judgecal.prompts import ANCHORED_PAIRWISE, NAIVE_PAIRWISE, render


def test_render_fills_everything():
    text = render(ANCHORED_PAIRWISE, "Q?", "first ans", "second ans", ["point one"], ["bad claim"])
    assert "Q?" in text and "first ans" in text and "second ans" in text
    assert "- point one" in text and "- bad claim" in text
    assert "{" in text and "{question}" not in text


def test_anchored_prompt_has_the_fixes():
    assert "Length is not a criterion" in ANCHORED_PAIRWISE
    assert "order of the answers carries no information" in ANCHORED_PAIRWISE
    for anchor in ("5 =", "4 =", "3 =", "2 =", "1 ="):
        assert anchor in ANCHORED_PAIRWISE


def test_naive_prompt_is_bare():
    text = render(NAIVE_PAIRWISE, "Q", "x", "y")
    assert "rubric" not in text.lower()
    assert '"winner"' in text
