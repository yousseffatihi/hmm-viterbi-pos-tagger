# Part-of-speech tagging with a hidden Markov model and Viterbi decoding

A first-order (bigram) HMM tagger written from scratch and evaluated on the Brown
corpus. In 10-fold cross-validation over 1.16 million words, it tags **91.9%** of words
correctly, against 87.8% for a most-frequent-tag baseline.

![Cross-validated accuracy](figures/cv_accuracy.png)

## Model

For words $w_1 \dots w_T$, the tagger finds the tag sequence $t_1 \dots t_T$ that maximises

$$\log \pi(t_1) + \log B(w_1 \mid t_1) + \sum_{i=2}^{T} \big[ \log A(t_i \mid t_{i-1}) + \log B(w_i \mid t_i) \big]$$

- **π** (first tag), **A** (tag to tag) and **B** (tag to lower-cased word) are relative
  frequencies counted from hand-tagged sentences.
- Any event not seen in training gets a fixed value of 10⁻⁶. This is a floor, not proper
  smoothing, so the distributions do not sum exactly to 1.
- Viterbi decoding is exact, runs in log space, and takes O(T·N²) time for N tags. The unit
  tests check it against brute-force search over every tag sequence.

## Method

- **Data:** the Brown corpus, with 500 documents, 15 genres, 57,340 sentences and 1,161,192
  tokens. The original Brown tags are used in full (472 tags, including title and headline
  variants such as `NN-TL`), and only an exact match counts as correct.
- **Splits:** by document and balanced by genre, so no document appears in both training
  and test data.
- **Baseline:** each word gets its most common training tag; unknown words get the most
  common tag overall.
- **Known and unknown words:** a word is *unknown* if its lower-cased form is not in the
  training data.
- **Intervals:** 95% throughout. Cross-validation intervals resample whole documents (2,000
  bootstrap samples). The other experiments use t-intervals over 10 random splits; their
  training sets overlap, so those intervals are approximate.

## Results

### 1. Cross-validated accuracy

| | All words | Known words | Unknown words |
|---|---|---|---|
| Most-frequent-tag baseline | 87.8% [87.5, 88.1] | 90.2% [89.9, 90.4] | 21.4% [20.0, 23.0] |
| **HMM + Viterbi** | **91.9%** [91.7, 92.2] | **94.2%** [94.0, 94.4] | **28.2%** [27.3, 29.1] |

The HMM gains 4.1 points [4.0, 4.3]. Unknown words are only 3.5% of the tokens but cause 31%
of the HMM's errors.

### 2. Amount of training data

![Learning curve](figures/learning_curve.png)

With 100 to 200 sentences the HMM is no better than the baseline. It pulls ahead as data
grows, and its lead levels off at about 4 points. Shaded bands are 95% intervals.

### 3. Does unsupervised retraining help?

`Viterbi.train()` re-tags the training sentences with the model's own output and re-estimates
the parameters (hard EM, also called Viterbi training).

![Effect of train()](figures/train_effect.png)

Starting from 500 hand-tagged sentences, five iterations changed accuracy by −0.18 points
[−0.31, −0.06]. The effect is small, but there is no sign of a benefit, so the released model
does not use it. This tests retraining on the *same* sentences; adding new untagged text was
not tested.

### 4. Accuracy by genre

![Accuracy by genre](figures/genre_accuracy.png)

Fiction genres are easiest and news is hardest. Some genres are small (science fiction has 6
documents), so small differences between genres should not be over-read.

### 5. Errors

![Confusion matrix](figures/confusion_matrix.png)

The figure shows the 14 tags involved in the most errors. The largest source is `NN-TL` (a
noun inside a title) against plain `NN`. Lower-casing every word discards the capital letter
that would help separate them, and likewise hurts proper nouns (`NP`, 67% correct). Past
tense and past participle (`VBD`/`VBN`) are also often swapped.

## Limitations

- Unknown words get no help from spelling: suffixes, capitals and digits are ignored.
- The fixed 10⁻⁶ floor was not tuned.
- A tag depends only on the one before it.
- Brown is edited American English from 1961; accuracy on other text will probably be lower.
- Results use the full Brown tag set, so they are not comparable with published figures for
  smaller tag sets.

## Reproducing

```bash
pip install -r requirements.txt
python __main__.py                      # build the model from all of Brown and save it
python test.py                          # demo: load the saved model and tag a sentence
python -m unittest tests.test_viterbi   # decoder tests
python experiments/run_experiments.py   # all experiments; about 4 minutes on 7 cores
python experiments/plot_results.py      # redraw the figures from results/
python evaluate.py --iterations 1       # quick check on one small split
```

The first run downloads the Brown corpus through NLTK. Seeds are fixed, and two full runs gave
identical result files. Tested with Python 3.14 on Linux; `run_experiments.py` needs Linux or
macOS because it forks worker processes.

`my_trained_viterbi.pkl` is built from the **whole** corpus, so testing it on Brown would
overstate its accuracy. It is a pickle file: only load copies you trust.

## Layout

| Path | Contents |
|---|---|
| `utils/viterbi.py` | the model: estimation, decoding, retraining, save and load |
| `corpus_manager.py` | loads and caches the Brown corpus |
| `evaluate.py` | quick accuracy check |
| `experiments/` | full experiments and plotting |
| `results/` | the numbers behind every figure |
| `figures/` | the figures above |
| `tests/` | decoder tests |

## References

- W. N. Francis and H. Kučera (1979). *Brown Corpus Manual*. Brown University.
- A. J. Viterbi (1967). Error bounds for convolutional codes and an asymptotically optimum
  decoding algorithm. *IEEE Transactions on Information Theory*, 13(2), 260–269.
- L. R. Rabiner (1989). A tutorial on hidden Markov models and selected applications in speech
  recognition. *Proceedings of the IEEE*, 77(2), 257–286.
