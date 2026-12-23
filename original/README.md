# Original coursework version

`viterbi.py` is the `Viterbi` class as I first wrote it for my Master's NLP module, unchanged.
It multiplies raw probabilities and loops over every pair of tags in plain Python.

`compare.py` checks it against the current decoder in `utils/viterbi.py`, which adds
logarithms and does the same search with NumPy. Run it from the project root:

```bash
python original/compare.py
```
