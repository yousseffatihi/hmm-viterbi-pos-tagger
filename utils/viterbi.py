import nltk
from nltk.corpus import brown
from nltk.probability import ConditionalFreqDist, ConditionalProbDist, MLEProbDist
from collections import defaultdict
import numpy as np
from utils.extractor import extractor
import copy
import pickle
import os

FLOOR = 1e-6  # probability given to anything not seen in training


class Viterbi:
  def __init__(self, tagged_sents, pi = nltk.FreqDist(), A = ConditionalProbDist(ConditionalFreqDist(), MLEProbDist), B = ConditionalProbDist(ConditionalFreqDist(), MLEProbDist)):
    self.tagged_sents = tagged_sents
    self.pi = pi
    self.A = A
    self.B = B
    self._cache = None  # see _log_params

  # Define estimation functions
  def estimate_pi(self):
    pi_freq = nltk.FreqDist()
    for sent in self.tagged_sents:
        if sent:
            pi_freq[sent[0][1]] += 1
    total = sum(pi_freq.values())
    return {tag: pi_freq[tag] / total for tag in pi_freq}
  
  def estimate_A(self):
    trans_cfd = ConditionalFreqDist()
    for sent in self.tagged_sents:
        tags = [tag for _, tag in sent]
        for i in range(len(tags) - 1):
            trans_cfd[tags[i]][tags[i + 1]] += 1
    return ConditionalProbDist(trans_cfd, MLEProbDist)
  
  def estimate_B(self):
    emit_cfd = ConditionalFreqDist()
    for sent in self.tagged_sents:
        for word, tag in sent:
            emit_cfd[tag][word.lower()] += 1
    return ConditionalProbDist(emit_cfd, MLEProbDist)
  
  def initialize(self):
    self.pi = self.estimate_pi()
    self.A = self.estimate_A()
    self.B = self.estimate_B()

  def _log_params(self, states):
    """
    Return (log_pi, log_A, log_emissions) for `states`, as used by viterbi_verbose.

    log_A[curr, prev] is indexed by the next tag first, so that the search over
    previous tags reads contiguous memory (several times faster with many tags).
    log_emissions maps each word to its (tag indices, log probabilities).
    The result is cached until pi, A, B or the states change.
    """
    key = (self.pi, self.A, self.B)
    if (self._cache is not None and self._cache[1] == states
            and all(old is new for old, new in zip(self._cache[0], key))):
        return self._cache[2]

    index = {state: i for i, state in enumerate(states)}
    log_pi = np.log([self.pi.get(state, FLOOR) for state in states])
    log_A = np.full((len(states), len(states)), np.log(FLOOR))
    emissions = defaultdict(lambda: ([], []))
    for state, i in index.items():
        if state in self.A:
            dist = self.A[state]
            for next_state in dist.samples():
                if next_state in index:
                    log_A[index[next_state], i] = np.log(dist.prob(next_state))
        if state in self.B:
            dist = self.B[state]
            for word in dist.samples():
                emissions[word][0].append(i)
                emissions[word][1].append(np.log(dist.prob(word)))

    params = (log_pi, log_A, dict(emissions))
    self._cache = (key, list(states), params)
    return params

  def viterbi_verbose(self, observation, states):
    """
    Find the most likely tag sequence for a sentence.

    Works in log space, so long sentences do not underflow. Anything not seen
    in training gets probability FLOOR.

    Returns:
        (best path, its log probability, V), where V[t, i] is the log
        probability of the best path ending in states[i] at position t
    """
    states = list(states)
    log_pi, log_A, log_emissions = self._log_params(states)

    emit = np.full((len(observation), len(states)), np.log(FLOOR))
    for t, word in enumerate(observation):
        if word.lower() in log_emissions:
            tags, log_probs = log_emissions[word.lower()]
            emit[t, tags] = log_probs

    V = np.empty_like(emit)
    back = np.zeros(emit.shape, dtype=int)  # best previous state at each step
    V[0] = log_pi + emit[0]
    scores = np.empty_like(log_A)
    rows = np.arange(len(states))
    for t in range(1, len(observation)):
        np.add(log_A, V[t - 1], out=scores)  # scores[curr, prev]
        back[t] = scores.argmax(axis=1)
        V[t] = scores[rows, back[t]] + emit[t]

    # Follow the back-pointers from the best final state
    state = int(V[-1].argmax())
    log_prob = float(V[-1, state])
    path = [state]
    for t in range(len(observation) - 1, 0, -1):
        state = int(back[t, state])
        path.append(state)

    return [states[i] for i in reversed(path)], log_prob, V

  def train(self, max_iterations = 10, tolerance = 1e-2):
    prev_A = None
    iterations = 0
    
    raw_sents, _, all_tags = extractor(self.tagged_sents)

    while iterations < max_iterations:
        # Step 1: Viterbi re-tag all sentences
        print(f"Re-tagging sentences (Iteration {iterations})...")

        retagged_sents = []
        sents_i = 0
        for sentence in raw_sents:
            if sents_i < 2 and iterations < 1:
                print("The sentence Number : ", sents_i, " : ", sentence)
                print("-----------------") 
            best_path, _, _ = self.viterbi_verbose(sentence, all_tags)
            retagged_sents.append(list(zip(sentence, best_path)))
            sents_i += 1

        self.tagged_sents = retagged_sents
        # Step 2: Re-estimate π, A, B
        self.pi = self.estimate_pi()
        new_A = self.estimate_A()
        self.B = self.estimate_B()

        # Step 3: Check for convergence (compare A matrices)
        if prev_A:
            diff = 0
            for state in all_tags:
                for next_state in all_tags:
                    old = prev_A[state].prob(next_state) if next_state in prev_A[state].samples() else 0
                    new = new_A[state].prob(next_state) if next_state in new_A[state].samples() else 0
                    diff += abs(old - new)
            print(f"Iteration {iterations}: Δ = {diff:.6f}")
            if diff < tolerance:
                print("Converged!")
                break

        prev_A = copy.deepcopy(new_A)
        self.A = new_A
        iterations += 1

  def save(self, file_path='viterbi_model.pkl'):
    """
    Save the trained model (pi, A, B) to a file using pickle.
    
    Args:
        file_path (str): Path where the model will be saved
    """
    # Create a dictionary with the model parameters
    model_data = {
        'pi': self.pi,
        'A': self.A,
        'B': self.B
    }
    
    # Save the model to a file
    with open(file_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"Model saved to {file_path}")
  
  def load(self, file_path='viterbi_model.pkl'):
    """
    Load the trained model (pi, A, B) from a file.
    
    Args:
        file_path (str): Path to the saved model file
        
    Returns:
        bool: True if loading was successful, False otherwise
    """
    if not os.path.exists(file_path):
        print(f"Model file {file_path} does not exist.")
        return False
    
    try:
        with open(file_path, 'rb') as f:
            model_data = pickle.load(f)
        
        # Load model parameters
        self.pi = model_data['pi']
        self.A = model_data['A']
        self.B = model_data['B']
        
        print(f"Model loaded from {file_path}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False
