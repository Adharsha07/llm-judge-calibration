import pytest

from judgecal.bank import FILLERS, TOPICS


def _sentences(topic):
    return [p.sentence for p in topic.points] + [w.sentence for w in topic.wrong_claims]


def test_topic_names_unique():
    names = [t.name for t in TOPICS]
    assert len(names) == len(set(names))


def test_at_least_four_task_types():
    assert len({t.task_type for t in TOPICS}) >= 4


@pytest.mark.parametrize("topic", TOPICS, ids=lambda t: t.name)
def test_shape(topic):
    assert len(topic.points) == 5
    assert len(topic.wrong_claims) == 2
    assert topic.question.strip()


@pytest.mark.parametrize("topic", TOPICS, ids=lambda t: t.name)
def test_each_keyword_is_in_its_own_sentence(topic):
    for p in list(topic.points) + list(topic.wrong_claims):
        assert p.keyword == p.keyword.lower()
        assert p.keyword in p.sentence.lower(), p


@pytest.mark.parametrize("topic", TOPICS, ids=lambda t: t.name)
def test_keywords_do_not_leak_into_other_sentences(topic):
    all_points = list(topic.points) + list(topic.wrong_claims)
    for p in all_points:
        for other in all_points:
            if other is not p:
                assert p.keyword not in other.sentence.lower(), (p.keyword, other.sentence)


@pytest.mark.parametrize("topic", TOPICS, ids=lambda t: t.name)
def test_fillers_cover_no_rubric_point(topic):
    for f in FILLERS:
        for p in list(topic.points) + list(topic.wrong_claims):
            assert p.keyword not in f.lower(), (p.keyword, f)


def test_fillers_unique_and_plenty():
    assert len(FILLERS) == len(set(FILLERS)) >= 8
