"""Diacritic accuracy and word error rate, chosen on dev and scored once on test."""

import json
import pathlib
import time

from diacritize.corpus import load, split
from diacritize.features import dataset
from diacritize.model import MostFrequent, NoDiacritics, Softmax, WordLookup

TRAIN_WORDS = 60000
DEV_WORDS = 4000
TEST_WORDS = 4000
EPOCHS = 4


def words_from(docs, limit):
    out = []
    for document in docs:
        out.extend(document["diacritised"].split())
        if len(out) >= limit:
            break
    return out[:limit]


def assemble(letters_list, marks):
    return "".join(letter + mark for letter, mark in zip(letters_list, marks))


def word_error_rate(gold_words, predicted_words):
    wrong = sum(1 for gold, predicted in zip(gold_words, predicted_words) if gold != predicted)
    return round(wrong / len(gold_words), 4)


def letter_accuracy(gold, predicted):
    return round(sum(1 for a, b in zip(gold, predicted) if a == b) / len(gold), 4)


def word_letter_accuracy(gold_words, predicted_words):
    """Letter accuracy from whole words, so every system is measured the same way."""
    from diacritize.corpus import letters

    correct = total = 0
    for gold, predicted in zip(gold_words, predicted_words):
        gold_marks = [marks for letter, marks in letters(gold)]
        predicted_marks = [marks for letter, marks in letters(predicted)]
        for a, b in zip(gold_marks, predicted_marks):
            correct += int(a == b)
            total += 1
    return round(correct / total, 4) if total else 0.0


def predict_words(model, words):
    """Predict every letter's marks, then rebuild each word."""
    from diacritize.corpus import LETTER, letters

    matrix, _, spans = dataset(words)
    marks = model.predict(matrix)
    out = []
    for word, (start, end) in zip(words, spans):
        pairs = letters(word)
        predicted = marks[start:end]
        cursor = 0
        built = []
        for letter, _ in pairs:
            if LETTER.match(letter):
                built.append(letter + (predicted[cursor] if cursor < len(predicted) else ""))
                cursor += 1
            else:
                built.append(letter)
        out.append("".join(built))
    return out


def run(epochs=EPOCHS):
    rows = load()
    train_docs, dev_docs, test_docs = split(rows)
    train_words = words_from(train_docs, TRAIN_WORDS)
    dev_words = words_from(dev_docs, DEV_WORDS)
    test_words = words_from(test_docs, TEST_WORDS)

    train_matrix, train_labels, _ = dataset(train_words)
    dev_matrix, dev_labels, _ = dataset(dev_words)
    test_matrix, test_labels, _ = dataset(test_words)

    lookup = WordLookup().fit_words(train_words)
    results = {}

    def report(name, dev_pred, test_pred, dev_out=None, test_out=None):
        results[name] = {
            "diacritic_accuracy": letter_accuracy(dev_labels, dev_pred),
            "dev_word_error": word_error_rate(dev_words, dev_out) if dev_out else None,
            "test_diacritic_accuracy": letter_accuracy(test_labels, test_pred),
            "test_word_error": word_error_rate(test_words, test_out) if test_out else None,
        }

    from diacritize.corpus import strip_marks

    none = NoDiacritics()
    report("no_diacritics", none.predict(dev_matrix), none.predict(test_matrix),
           [strip_marks(word) for word in dev_words], [strip_marks(word) for word in test_words])
    frequent = MostFrequent().fit(train_matrix, train_labels)
    report("most_frequent_mark", frequent.predict(dev_matrix), frequent.predict(test_matrix))
    dev_lookup = lookup.predict_words(dev_words)
    test_lookup = lookup.predict_words(test_words)
    results["word_lookup"] = {
        "diacritic_accuracy": word_letter_accuracy(dev_words, dev_lookup),
        "dev_word_error": word_error_rate(dev_words, dev_lookup),
        "test_diacritic_accuracy": word_letter_accuracy(test_words, test_lookup),
        "test_word_error": word_error_rate(test_words, test_lookup),
    }

    started = time.time()
    model = Softmax(sorted(set(train_labels)), epochs=epochs).fit(train_matrix, train_labels)
    training_seconds = round(time.time() - started, 1)
    dev_out = predict_words(model, dev_words)
    test_out = predict_words(model, test_words)
    report("window_softmax", model.predict(dev_matrix), model.predict(test_matrix), dev_out, test_out)

    # The honest split: words the lookup has seen, and words it has not.
    seen_index = [i for i, word in enumerate(test_words) if strip_marks(word) in lookup.table]
    unseen_index = [i for i, word in enumerate(test_words) if strip_marks(word) not in lookup.table]

    def subset(rows, indexes):
        return [rows[i] for i in indexes]

    breakdown = {
        "seen_words": len(seen_index), "unseen_words": len(unseen_index),
        "seen_share": round(len(seen_index) / len(test_words), 3),
        "model": {"letter_accuracy_unseen": word_letter_accuracy(subset(test_words, unseen_index),
                                                                 subset(test_out, unseen_index)),
                  "word_error_unseen": word_error_rate(subset(test_words, unseen_index),
                                                       subset(test_out, unseen_index))},
        "lookup": {"letter_accuracy_unseen": word_letter_accuracy(subset(test_words, unseen_index),
                                                                  subset(test_lookup, unseen_index)),
                   "word_error_unseen": word_error_rate(subset(test_words, unseen_index),
                                                        subset(test_lookup, unseen_index))},
    }
    chosen = "window_softmax"
    return {"train_words": len(train_words), "dev_words": len(dev_words),
            "test_words": len(test_words), "train_positions": int(train_matrix.shape[0]),
            "classes": len(set(train_labels)), "epochs": epochs,
            "training_seconds": training_seconds, "chosen": chosen, "results": results,
            "unseen_breakdown": breakdown}


def main():
    result = run()
    print("Arabic diacritisation · %d train words (%d positions) · %d dev · %d test · %d classes"
          % (result["train_words"], result["train_positions"], result["dev_words"],
             result["test_words"], result["classes"]))
    print("training: %d epochs in %.1fs\n" % (result["epochs"], result["training_seconds"]))
    print("%-20s %10s %10s %10s %10s" % ("system", "dev acc", "dev WER", "test acc", "test WER"))
    for name, row in result["results"].items():
        print("%-20s %10s %10s %10s %10s" % (name, row["diacritic_accuracy"],
                                             row["dev_word_error"] if row["dev_word_error"] is not None else "-",
                                             row["test_diacritic_accuracy"],
                                             row["test_word_error"] if row["test_word_error"] is not None else "-"))
    breakdown = result["unseen_breakdown"]
    print("\ntest words the lookup never saw: %d of %d (%.0f%%)"
          % (breakdown["unseen_words"], breakdown["seen_words"] + breakdown["unseen_words"],
             100 * (1 - breakdown["seen_share"])))
    print("  %-20s letter acc %.3f · WER %.3f" % ("window_softmax",
          breakdown["model"]["letter_accuracy_unseen"], breakdown["model"]["word_error_unseen"]))
    print("  %-20s letter acc %.3f · WER %.3f" % ("word_lookup",
          breakdown["lookup"]["letter_accuracy_unseen"], breakdown["lookup"]["word_error_unseen"]))
    pathlib.Path("results.json").write_text(json.dumps(result, indent=2))
    print("\nwrote results.json")


if __name__ == "__main__":
    main()
