"""Build the tagger from the whole Brown corpus and save it."""
from corpus_manager import load_brown_corpus
from utils.next_word import NextWord
from utils.viterbi import Viterbi

tagged_sents = load_brown_corpus()

print("-----------------")
print("Length of all sents :", len(tagged_sents))
print("-----------------")

# The counts come straight from the human-made tags. train() is not used: it
# replaces those tags with the model's own guesses, which lowered held-out
# accuracy (see evaluate.py).
viterbi = Viterbi(tagged_sents)
viterbi.initialize()

viterbi.save("my_trained_viterbi.pkl")

# Word pairs, used by the app's next-word suggestions
predictor = NextWord(viterbi, sorted(viterbi.B.conditions()))
predictor.save_pairs("next_word_pairs.npz", predictor.count_pairs(tagged_sents))

observation = ["I", "remember", "all", "those", "things", ",", "and", "all", "the", "things", "about", "them", "."]
states = list(viterbi.B.conditions())  # POS tags seen in training

best_path, best_log_prob, _ = viterbi.viterbi_verbose(observation, states)

print("-----------------")
print("Best Path:")
print(list(zip(observation, best_path)))
print("-----------------")
print("final_log_prob : ", best_log_prob)
print("-----------------")
