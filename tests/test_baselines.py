from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from tashkeel.arabic import strip_diacritics
from tashkeel.metrics import score_corpus
from tashkeel.models.baselines import MostFrequentWord, NoDiacritics

TRAIN = [
    "كَتَبَ الْوَلَدُ الدَّرْسَ.",
    "كَتَبَ زَيْدٌ «الدَّرْسَ»",
    "كُتِبَ الدَّرْسُ",
]


def test_no_diacritics_strips_marks() -> None:
    assert NoDiacritics().predict(["كَتَبَ، الْوَلَدُ"]) == ["كتب، الولد"]


def test_most_frequent_form_wins() -> None:
    model = MostFrequentWord().fit(TRAIN)
    assert model.table["كتب"] == "كَتَبَ"  # 2 of 3
    assert model.table["الدرس"] == "الدَّرْسَ"  # punctuation around it is ignored


def test_punctuation_and_spacing_are_kept() -> None:
    model = MostFrequentWord().fit(TRAIN)
    assert model.predict(["«كتب»  الدرس، عمرو!"]) == ["«كَتَبَ»  الدَّرْسَ، عمرو!"]


def test_scores_perfectly_on_its_own_training_line() -> None:
    model = MostFrequentWord().fit(["كَتَبَ الْوَلَدُ"])
    report = score_corpus(["كَتَبَ الْوَلَدُ"], model.predict(["كتب الولد"]))
    assert report.der["ce_incl"] == 0.0


text = st.text(alphabet=st.sampled_from("كتبالولدرسعمو َُِّْ،.«»!123abc\t"), max_size=60)


@settings(max_examples=200, deadline=None)
@given(text)
def test_baselines_never_change_the_text(line: str) -> None:
    source = strip_diacritics(line)
    model = MostFrequentWord().fit(TRAIN)
    for system in (NoDiacritics(), model):
        (pred,) = system.predict([source])
        assert strip_diacritics(pred) == source
