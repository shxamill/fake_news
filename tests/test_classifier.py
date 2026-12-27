import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from classifier import clean_text, load_model, score  # noqa: E402

ARTICLE = (
    "The finance ministry on Tuesday published a draft budget that raises spending on roads "
    "and schools, a spokesman told reporters. Lawmakers are expected to vote on it next month."
)


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_clean_text_removes_links_symbols_and_case():
    assert clean_text("BREAKING! See https://example.com/a?b=1 Now") == "breaking see  now"


def test_score_is_a_probability(model):
    probability, words = score(ARTICLE, *model)
    assert 0 <= probability <= 1
    assert 0 < len(words) <= 8


def test_words_are_sorted_by_influence(model):
    _, words = score(ARTICLE, *model)
    sizes = [abs(push) for _, push in words]
    assert sizes == sorted(sizes, reverse=True)


def test_unknown_words_have_no_influence(model):
    _, words = score("zzqx wvvk", *model)
    assert words == []


def test_reuters_is_the_strongest_clue(model):
    """Documents the shortcut the model learned. See "What the accuracy hides" in the README."""
    classifier, tfidf = model
    names = tfidf.get_feature_names_out()
    assert names[abs(classifier.coef_[0]).argmax()] == "reuters"


def test_adding_the_word_reuters_raises_the_score(model):
    plain, _ = score(ARTICLE, *model)
    tagged, words = score("WASHINGTON (Reuters) - " + ARTICLE, *model)
    assert tagged > plain
    assert words[0][0] == "reuters"
