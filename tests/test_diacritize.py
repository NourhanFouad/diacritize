import numpy as np
import pytest
from scipy.sparse import csr_matrix

from diacritize.corpus import canonical, letters, load, split, strip_marks
from diacritize.evaluate import letter_accuracy, word_error_rate
from diacritize.features import dataset, features_for, word_positions
from diacritize.model import MostFrequent, NoDiacritics, Softmax, WordLookup

FATHA, DAMMA, SUKUN, SHADDA = "\u064e", "\u064f", "\u0652", "\u0651"


def test_letters_pair_marks_with_their_letter():
    pairs = letters("كَتَبَ")
    assert pairs[0] == ("ك", FATHA)
    assert strip_marks("كَتَبَ") == "كتب"


def test_canonical_puts_shadda_first():
    assert canonical([FATHA, SHADDA]) == [SHADDA, FATHA]


def test_split_keeps_documents_apart():
    rows = load()
    train, dev, test = split(rows)
    assert len(train) + len(dev) + len(test) == len(rows)
    assert not set(id(row) for row in train) & set(id(row) for row in test)


def test_word_positions_skip_punctuation():
    positions = word_positions("كتاب،")
    assert len(positions) == 4
    assert all(letter.strip() for _, letter, _ in positions)


def test_features_are_deterministic_and_bounded():
    pairs = letters("الكتاب")
    first = features_for(pairs, 2, len(pairs))
    second = features_for(pairs, 2, len(pairs))
    assert first == second
    assert all(0 <= bucket < (1 << 18) for bucket in first)
    assert len(first) == 11


def test_dataset_spans_match_letter_counts():
    words = ["كتب", "الكتاب"]
    matrix, labels, spans = dataset(words)
    assert matrix.shape[0] == len(labels) == 9      # 3 letters + 6 letters
    assert spans == [(0, 3), (3, 9)]


def test_softmax_learns_a_separable_problem():
    matrix = csr_matrix(np.array([[1.0, 0.0], [1.1, 0.0], [0.0, 1.0], [0.0, 1.1]], dtype=np.float32))
    model = Softmax(["", FATHA], epochs=40, learning_rate=2.0, batch=2).fit(
        matrix, ["", "", FATHA, FATHA])
    assert model.predict(matrix) == ["", "", FATHA, FATHA]


def test_baselines_behave():
    matrix = csr_matrix(np.zeros((3, 2), dtype=np.float32))
    assert NoDiacritics().predict(matrix) == ["", "", ""]
    frequent = MostFrequent().fit(matrix, ["", FATHA, FATHA])
    assert frequent.predict(matrix) == [FATHA] * 3
    lookup = WordLookup().fit_words(["كَتَبَ", "كَتَبَ", "قَلَمٌ"])
    assert lookup.predict_words(["كتب"]) == ["كَتَبَ"]
    assert lookup.predict_words(["مدرسة"]) == ["مدرسة"]      # unseen: left plain


def test_metrics_on_hand_numbers():
    assert letter_accuracy(["", FATHA, DAMMA], ["", FATHA, SUKUN]) == pytest.approx(2 / 3, abs=1e-4)
    assert word_error_rate(["كَتَبَ", "قَلَمٌ"], ["كَتَبَ", "قلم"]) == pytest.approx(0.5)
