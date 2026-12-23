# HMM part-of-speech tagger with Viterbi decoding

A hidden Markov model that works out whether each word is a noun, verb, adjective and so on,
written from scratch in Python, with a desktop app that shows **how** the Viterbi algorithm
reaches its answer.

<img src="figures/demo.gif" width="760" alt="The app tags a sentence, steps through the Viterbi grid, then predicts the next word">

| | |
|---|---|
| **91.9%** of words tagged correctly | 10-fold cross-validation on 1.16 million words with 472 possible tags; a simple baseline gets 87.8% |
| **About 140× faster** than my first version | Same tags on all 100 comparison sentences |
| **91.4%** on podcasts, vlogs and news from 2020–2024 | Trained only on text from 1961; uses 13 simplified word classes, so not comparable with 91.9% |

## Background

**Stage 1: Master's coursework.** I wrote the original tagger, with its Viterbi decoder and
training loop, for the NLP module of my Master's Degree in Computer Science & Artificial
Intelligence at Ibn Tofail University, Faculty of Science (2022–2024). My original `Viterbi`
class is kept unchanged in [`original/`](original).

**Stage 2: December 2026.** I extended the project with AI assistance (Claude), which wrote much of
the new code: a faster decoder, cross-validated evaluation, a test on modern media, a next-word
model built from 2020 news, and the desktop app.

## What I learned from it

- **Measure before improving.** My original training loop re-tagged its own data and learned from the
  result. Testing showed that this slightly *lowers* accuracy.
- **Long sentences break raw probabilities.** Multiplying hundreds of small numbers reaches zero.
  Adding logarithms fixes it.
- **Unknown words are the weak spot.** They are 3.5% of the text but cause 31% of the errors.
- **A closer match beats more data.** On modern media, a model trained on a fifth as much text, but
  text more like the test, scored 1.1 points higher.

Details, confidence intervals and limitations are in the [full report](docs/REPORT.md).

![Accuracy of the HMM and the baseline](figures/cv_accuracy.png)

## Try it

```bash
git clone https://github.com/yousseffatihi/hmm-viterbi-pos-tagger.git
cd hmm-viterbi-pos-tagger
pip install -r requirements.txt
python app.py
```

Tested with Python 3.14 on Ubuntu. The trained models are included, so the app works offline.

- **Tag text:** colours each word by type and explains its tag in plain English
- **Viterbi steps:** plays the algorithm one word at a time
- **Next word:** builds a sentence by choosing predictions, using text from 1961 or 2020
- **Explore model** and **Results:** what the model learned, and how well it does

## Code

| Path | Contents |
|---|---|
| [`utils/viterbi.py`](utils/viterbi.py) | the model: estimation, decoding, training, save and load |
| [`utils/next_word.py`](utils/next_word.py) | next-word prediction |
| [`original/`](original) | my coursework version and a before-and-after comparison |
| [`app.py`](app.py), [`gui/`](gui) | the desktop app |
| [`experiments/`](experiments), [`results/`](results) | every experiment and the numbers behind each figure |
| [`tests/`](tests) | automatic tests, including the decoder against brute force |

## License

The code is under the [MIT License](LICENSE). The training texts are not included and keep their own
terms: the Brown corpus, [GUM](https://github.com/UniversalDependencies/UD_English-GUM) and
[News Crawl](https://data.statmt.org/news-crawl/).
