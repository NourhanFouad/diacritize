"""Character-window features for one letter position.

Arabic diacritics depend on the letter, its neighbours, and where the letter sits
in the word, so the window is +/- 3 letters and the position is encoded.
"""

import zlib

import numpy as np
from scipy.sparse import csr_matrix

from diacritize.corpus import LETTER, letters

WINDOW = 3
BUCKETS = 1 << 18


def _bucket(token):
    return zlib.crc32(token.encode("utf-8")) % BUCKETS


def word_positions(word):
    """(index in the letters list, letter, marks) for one word."""
    return [(index, letter, marks) for index, (letter, marks) in enumerate(letters(word))
            if LETTER.match(letter)]


def features_for(pairs, index, word_length):
    letter, _ = pairs[index]
    window = []
    for offset in range(-WINDOW, WINDOW + 1):
        position = index + offset
        neighbour = pairs[position][0] if 0 <= position < len(pairs) else "^"
        window.append("%d:%s" % (offset, neighbour))
    tokens = window + ["pos:%d" % min(index, 3), "len:%d" % min(word_length, 9),
                       "suf:%d" % min(len(pairs) - index - 1, 3), "letter:%s" % letter]
    return [_bucket(token) for token in tokens]


def dataset(words, limit=None):
    """Flatten words into (matrix, labels, word spans)."""
    rows, labels, spans = [], [], []
    for word in words[:limit] if limit else words:
        pairs = letters(word)
        indexes = [index for index, letter, _ in word_positions(word)]
        start = len(labels)
        for index in indexes:
            rows.append(features_for(pairs, index, len(pairs)))
            labels.append(pairs[index][1] or "")
        spans.append((start, len(labels)))
    columns = np.concatenate([np.array(row) for row in rows]) if rows else np.array([])
    indices = np.repeat(np.arange(len(rows)), len(rows[0])) if rows else np.array([])
    data = np.ones(len(columns), dtype=np.float32)
    matrix = csr_matrix((data, (indices, columns)), shape=(len(rows), BUCKETS))
    return matrix, labels, spans
