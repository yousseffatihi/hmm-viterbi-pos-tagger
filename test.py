"""Load the saved tagger and tag a sample sentence. Does not change the model."""
import sys

from utils.viterbi import Viterbi

viterbi = Viterbi([])  # Create an empty model
if not viterbi.load("my_trained_viterbi.pkl"):  # Load the saved parameters
    sys.exit("No usable model. Run `python __main__.py` first to create it.")

observation = ["I", "remember", "all", "those", "things", ",", "and", "all", "the", "things", "about", "them", "."]
states = list(viterbi.B.conditions())  # POS tags seen in training

best_path, best_log_prob, _ = viterbi.viterbi_verbose(observation, states)

print("-----------------")
print("Best Path:")
print(list(zip(observation, best_path)))
print("-----------------")
print("final_log_prob : ", best_log_prob)
print("-----------------")
