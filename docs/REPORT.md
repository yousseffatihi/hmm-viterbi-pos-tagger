# Method and results

[Back to the project page](../README.md)

A first-order (bigram) HMM tagger written from scratch and evaluated on the Brown
corpus. In 10-fold cross-validation over 1.16 million words, it tags **91.9%** of words
correctly, against 87.8% for a most-frequent-tag baseline.

![Cross-validated accuracy](../figures/cv_accuracy.png)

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

![Learning curve](../figures/learning_curve.png)

With 100 to 200 sentences the HMM is no better than the baseline. It pulls ahead as data
grows, and its lead levels off at about 4 points. Shaded bands are 95% intervals.

### 3. Does unsupervised retraining help?

`Viterbi.train()` re-tags the training sentences with the model's own output and re-estimates
the parameters (hard EM, also called Viterbi training).

![Effect of train()](../figures/train_effect.png)

Starting from 500 hand-tagged sentences, five iterations changed accuracy by −0.18 points
[−0.31, −0.06]. The effect is small, but there is no sign of a benefit, so the released model
does not use it. This tests retraining on the *same* sentences; adding new untagged text was
not tested.

### 4. Accuracy by genre

![Accuracy by genre](../figures/genre_accuracy.png)

Fiction genres are easiest and news is hardest. Some genres are small (science fiction has 6
documents), so small differences between genres should not be over-read.

### 5. Errors

![Confusion matrix](../figures/confusion_matrix.png)

The figure shows the 14 tags involved in the most errors. The largest source is `NN-TL` (a
noun inside a title) against plain `NN`. Lower-casing every word discards the capital letter
that would help separate them, and likewise hurts proper nouns (`NP`, 67% correct). Past
tense and past participle (`VBD`/`VBN`) are also often swapped.

### 6. Does a 1961 tagger still work on modern media?

![Accuracy on modern media](../figures/media_test.png)

The test set is every news, podcast and vlog text in
[GUM](https://github.com/UniversalDependencies/UD_English-GUM) created in 2020 or later: 17
documents and 17,256 words, from 2020 to 2024. It is never used for training. Brown and GUM use
different tags and split words differently, so Brown is re-split the way GUM is ("do" + "n't")
and all predictions are mapped to 13 shared word classes. Punctuation is not scored. **These
scores cannot be compared with the 91.9% above**, which uses 472 tags.

| Training text | Words correct on modern media |
|---|---|
| Brown, 1961 (1.16 million tokens) | 91.4% [90.5, 92.4] |
| **GUM without the test texts (237,000 tokens)** | **92.5%** [91.9, 93.1] |
| Brown + GUM, trained on the 13 classes | 91.3% [90.4, 92.1] |
| *For reference: Brown, tested on held-out Brown* | *95.3% [94.8, 95.7]* |

- The Brown model loses about 4 points on modern media, but still beats the baseline (88.0%).
- GUM does better by 1.1 points [0.5, 1.6] with a fifth of the text. It is closer in period,
  text type and labelling rules, and this test cannot separate those three.
- **Recency alone does not explain the loss.** The Brown model scores about the same on GUM media
  from before 2020: news 89.8%, podcasts 92.1% and vlogs 91.3%.
- Combining the corpora did not help. It required simplified tags, and those cost the Brown model
  1.6 points, which cancelled the gain from more text.
- The most common errors are the fillers "like" and "so", as in "it was, like, huge".

Only one of the 17 documents is news, so this is mostly a test of podcasts and vlogs. Some
differences in labelling rules remain after mapping and count as errors.

### 7. Predicting the next word

The app can grow the Viterbi table by one column: each word in the vocabulary is tried as the
next word and scored by the best path ending in it. Tags alone cannot tell "I" from "we", so by
default each step is mixed with how often the word followed the previous word in training. The mixing
weight (0.8) was chosen on separate development documents.

| Real next word is among the suggestions | Top 1 | Top 5 | Top 10 |
|---|---|---|---|
| Always the most common words | 7.1% | 18.5% | 24.7% |
| Tags only (plain Viterbi) | 12.1% | 24.8% | 31.4% |
| **Tags and word pairs** | **15.0%** | **28.3%** | **34.9%** |

Measured on 8,806 words from held-out Brown documents.

**From 1961 to 2020.** The app also has a model built from 200,000 lines (6.1 million tokens) of
[News Crawl 2020](https://data.statmt.org/news-crawl/). Those lines have no tags, so the Brown
tagger tagged them first and its mistakes carry over. For speed, known words could only take tags
they had in Brown, which agrees with the full search on 98.9% of words. Tested on 9,887 words of
unseen 2020 news:

| Real next word is among the suggestions | Top 1 | Top 5 | Top 10 |
|---|---|---|---|
| Brown, tags and word pairs | 12.1% | 24.6% | 31.1% |
| 2020 news, 50,000 lines | 14.7% | 28.9% | 36.2% |
| **2020 news, 200,000 lines** | **15.4%** | **30.2%** | **37.8%** |

The news model also learned from five times as much text as Brown has, so this gain is not only
about the period. This demonstrates the method; modern
language models predict far better.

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
python app.py                           # desktop app
python test.py                          # demo: load the saved model and tag a sentence
python -m unittest tests.test_viterbi tests.test_app tests.test_media_data
python experiments/run_experiments.py   # all experiments; about 4 minutes on 7 cores
python experiments/media_test.py        # modern media test; downloads GUM, under 1 minute
python experiments/next_word_test.py    # next-word test, about 1.5 minutes
python experiments/news_model.py        # 2020 news model, about 2 minutes; needs the News Crawl file in data/
python experiments/plot_results.py      # redraw the figures from results/
python original/compare.py              # original coursework decoder against the current one
python evaluate.py --iterations 1       # quick check on one small split
```

The first run downloads the Brown corpus through NLTK. Seeds are fixed, and two full runs gave
identical result files. Tested with Python 3.14 on Linux; `run_experiments.py` needs Linux or
macOS because it forks worker processes.

`my_trained_viterbi.pkl` is built from the **whole** corpus, so testing it on Brown would
overstate its accuracy. It is a pickle file: only load copies you trust.

GUM is licensed CC BY-NC-SA 4.0 and is downloaded from a fixed version, not stored here.

## References

- W. N. Francis and H. Kučera (1979). *Brown Corpus Manual*. Brown University.
- A. Zeldes (2017). The GUM corpus: creating multilayer resources from classroom annotation.
  *Language Resources and Evaluation*, 51(3), 709–725.
- A. J. Viterbi (1967). Error bounds for convolutional codes and an asymptotically optimum
  decoding algorithm. *IEEE Transactions on Information Theory*, 13(2), 260–269.
- L. R. Rabiner (1989). A tutorial on hidden Markov models and selected applications in speech
  recognition. *Proceedings of the IEEE*, 77(2), 257–286.
