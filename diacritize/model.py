"""Softmax regression over hashed character windows, plus the baselines that matter."""

import numpy as np


class Softmax:
    def __init__(self, classes, epochs=6, learning_rate=2.0, l2=1e-6, batch=256, seed=0):
        self.classes = list(classes)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.l2 = l2
        self.batch = batch
        self.seed = seed

    def fit(self, matrix, labels):
        index = {label: position for position, label in enumerate(self.classes)}
        targets = np.array([index[label] for label in labels])
        rows, features = matrix.shape
        self.weights = np.zeros((len(self.classes), features), dtype=np.float32)
        self.bias = np.zeros(len(self.classes), dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        for epoch in range(self.epochs):
            order = rng.permutation(rows)
            rate = self.learning_rate / (1.0 + 0.2 * epoch)
            for start in range(0, rows, self.batch):
                batch = order[start:start + self.batch]
                x = matrix[batch]
                logits = x @ self.weights.T + self.bias
                logits -= logits.max(axis=1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                probabilities[np.arange(len(batch)), targets[batch]] -= 1.0
                self.weights -= rate * ((probabilities.T @ x) / len(batch) + self.l2 * self.weights)
                self.bias -= rate * probabilities.mean(axis=0)
        return self

    def predict(self, matrix):
        logits = matrix @ self.weights.T + self.bias
        return [self.classes[position] for position in logits.argmax(axis=1)]


class NoDiacritics:
    """The floor: predict no marks at all."""

    def fit(self, matrix, labels):
        return self

    def predict(self, matrix):
        return [""] * matrix.shape[0]


class MostFrequent:
    """Every letter gets the most common mark in training."""

    def fit(self, matrix, labels):
        from collections import Counter
        self.label = Counter(labels).most_common(1)[0][0]
        return self

    def predict(self, matrix):
        return [self.label] * matrix.shape[0]


class WordLookup:
    """Memorise the diacritised form of each training word; fall back to nothing."""

    def fit(self, matrix, labels):
        return self

    def fit_words(self, words):
        from collections import Counter, defaultdict
        counts = defaultdict(Counter)
        for word in words:
            from diacritize.corpus import strip_marks
            counts[strip_marks(word)][word] += 1
        self.table = {key: value.most_common(1)[0][0] for key, value in counts.items()}
        return self

    def predict_words(self, words):
        """Keys are the undiacritised forms; unseen words come back undiacritised."""
        from diacritize.corpus import strip_marks

        return [self.table.get(strip_marks(word), strip_marks(word)) for word in words]
