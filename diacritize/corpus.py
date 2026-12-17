"""Tashkeela (CC BY 4.0) as (undiacritised, diacritised) pairs.

Tashkeela ships documents already diacritised; this module strips the marks to
get the input, keeps the marked text as the target, and splits by document so a
sentence never appears in both train and test.
"""

import pathlib
import re

import pyarrow.parquet as pq

MARKS = "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0670"
MARK_SET = set(MARKS)
LETTER = re.compile(r"[\u0621-\u064A\u066E-\u06D3]")


def load(root="."):
    table = pq.read_table(str(pathlib.Path(root) / "data" / "tashkeela-dev.parquet"))
    diacritised = table.column("diacratized").to_pylist()
    plain = table.column("text").to_pylist()
    rows = []
    for marked, stripped in zip(diacritised, plain):
        marked = re.sub(r"\s+", " ", marked).strip()
        stripped = re.sub(r"\s+", " ", stripped).strip()
        if len(stripped) < 40:
            continue
        rows.append({"diacritised": marked, "plain": stripped})
    return rows


def split(rows, train=0.7, dev=0.15):
    """By document, in order: no sentence crosses the boundary."""
    cut_train = int(len(rows) * train)
    cut_dev = int(len(rows) * (train + dev))
    return rows[:cut_train], rows[cut_train:cut_dev], rows[cut_dev:]


def letters(text):
    """(letter, marks-after-it) pairs, ignoring everything that is not a letter."""
    pairs = []
    for index, char in enumerate(text):
        if char in MARK_SET:
            continue
        if not LETTER.match(char):
            pairs.append((char, ""))
            continue
        marks = []
        cursor = index + 1
        while cursor < len(text) and text[cursor] in MARK_SET:
            marks.append(text[cursor])
            cursor += 1
        pairs.append((char, "".join(canonical(marks))))
    return pairs


def canonical(marks):
    """Shadda first, then the vowel, which is how the marks are usually written."""
    order = {"\u0651": 0, "\u064e": 1, "\u064f": 2, "\u0650": 3, "\u064b": 4,
             "\u064c": 5, "\u064d": 6, "\u0652": 7, "\u0670": 8}
    return sorted(marks, key=lambda mark: order.get(mark, 9))


def strip_marks(text):
    return "".join(char for char in text if char not in MARK_SET)
