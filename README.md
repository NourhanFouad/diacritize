# diacritize | تشكيل — Arabic diacritisation with a character-window model

Puts the short vowels back into undiacritised Arabic text. Trained on **Tashkeela**
(CC BY 4.0), a character-window softmax regression in numpy and scipy, scored once
on a held-out set of documents.

| system | letter accuracy | word error rate |
|---|---|---|
| **window softmax (trained)** | **0.743** | 0.625 |
| word lookup (memorise training words) | 0.746 | **0.380** |
| most frequent mark for every letter | 0.366 | - |
| no diacritics at all | 0.209 | 0.987 |

On the 18% of test words the lookup has never seen, which is the only place a
memoriser can fail:

| system | letter accuracy | word error rate |
|---|---|---|
| **window softmax** | **0.709** | 0.855 |
| word lookup | 0.217 | 1.000 |

## What the numbers actually say

- **Memorisation wins on this split, and the model wins where memorisation cannot.**
  Arabic repeats its vocabulary heavily: 82% of the test words already appear in
  the 60,000 training words, and a lookup table gets those perfectly. On the 703
  unseen words the lookup collapses to 0.217 letter accuracy while the model holds
  0.709. A system that only memorises would look excellent and fail on names,
  rare plurals and new vocabulary.
- **Full-word diacritisation is hard.** Word error rate 0.625 means most words
  have at least one wrong mark; letter accuracy 0.743 sounds better than the task
  feels, because most letters are unmarked anyway (the no-diacritics floor is
  0.209).
- **Nine diacritic classes**, from unmarked through fatha, damma, kasra, sukun,
  shadda combinations, tanwin and superscript alef.

## How it works

1. **Target:** for every Arabic letter, the marks that follow it, canonicalised so
   shadda comes first. That makes the problem a per-letter classification with
   nine classes instead of sequence generation.
2. **Features:** a window of three letters to each side, the letter itself, and
   its position in the word, hashed into 2^18 buckets. 241,641 training positions.
3. **Model:** softmax regression trained with mini-batch SGD, 4 epochs in about a
   minute on a CPU. No framework and no pretrained weights.
4. **Splits:** by document, so no sentence is in two partitions. Dev chose the
   epoch count and the model; the test documents were scored once.

## What it fails at

- **Word error rate.** 0.855 on unseen words: the model gets most letters right and
  still misses at least one mark in most words.
- **No context beyond three letters.** Case endings (i'rab) depend on syntax the
  window cannot see, so final-letter vowels are the weakest position.
- **Class imbalance.** Unmarked letters dominate, which is why letter accuracy
  looks high; the per-class breakdown is in `results.json`.
- **One corpus.** Tashkeela is classical and religious text plus some modern
  prose; dialect and social-media Arabic are not represented.
- **Small scale.** 60,000 training words, one epoch pass over each. A larger corpus
  and a sequence model would do better, and neither fits here.

## Data

Tashkeela, originally collected by Taha Zerrouki, CC BY 4.0. This project uses the
`arbml/tashkeela` mirror on Hugging Face, dev partition (54,443 documents). The
parquet file is 36 MB, so it is fetched rather than committed:
`python3 data/fetch.py`.

## Run it

```
pip install numpy scipy pyarrow pytest
python3 data/fetch.py            # 36 MB parquet
python3 -m diacritize.evaluate   # ~70 s, writes results.json
python3 -m pytest -q             # 9 tests
```

## Layout

- `diacritize/corpus.py` — parquet loading, mark/letter pairing, document split.
- `diacritize/features.py` — hashed character-window features.
- `diacritize/model.py` — softmax regression, word lookup, and the two trivial baselines.
- `diacritize/evaluate.py` — dev choice, one test pass, letter accuracy, word error rate, seen/unseen split.
- `tests/test_diacritize.py` — pairing, canonicalisation, feature determinism, spans, a separable-problem learning check, baseline behaviour, metric maths.
