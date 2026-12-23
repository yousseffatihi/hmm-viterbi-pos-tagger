import nltk
from nltk.corpus import brown
from nltk.probability import ConditionalFreqDist, ConditionalProbDist, MLEProbDist
from collections import defaultdict
import numpy as np
from utils.extractor import extractor
import copy
import pickle
import os


class Viterbi:
  def __init__(self, tagged_sents, pi = nltk.FreqDist(), A = ConditionalProbDist(ConditionalFreqDist(), MLEProbDist), B = ConditionalProbDist(ConditionalFreqDist(), MLEProbDist)):
    self.tagged_sents = tagged_sents
    self.pi = pi
    self.A = A
    self.B = B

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

  def viterbi_verbose(self, observation, states):
    V = [{}]  # Viterbi matrix: V[t][state] = max prob of being in `state` at time t
    path = {}  # Best path for each state

    # Initialize base cases (t == 0)
    for state in states:
        pi_prob = self.pi.get(state, 1e-6)
        emit_prob = self.B[state].prob(observation[0].lower()) if observation[0].lower() in self.B[state].samples() else 1e-6
        V[0][state] = pi_prob * emit_prob
        path[state] = [state]

    # Dynamic programming step
    for t in range(1, len(observation)):
      V.append({})
      new_path = {}

      for curr_state in states:
          max_prob = -1  # use -1 to catch "no path found" scenarios
          best_prev_state = None

          for prev_state in states:
              trans_prob = self.A[prev_state].prob(curr_state) if curr_state in self.A[prev_state].samples() else 1e-6
              emit_prob = self.B[curr_state].prob(observation[t].lower()) if observation[t].lower() in self.B[curr_state].samples() else 1e-6
              prob = V[t - 1].get(prev_state, 1e-12) * trans_prob * emit_prob

              if prob > max_prob:
                  max_prob = prob
                  best_prev_state = prev_state

          # Key Fix: handle when no best_prev_state found
          if best_prev_state is None:
              best_prev_state = states[0]  # fallback state
              max_prob = 1e-12             # fallback probability

          V[t][curr_state] = max_prob
          new_path[curr_state] = path.get(best_prev_state, [best_prev_state]) + [curr_state]

      path = new_path

    # Termination step
    n = len(observation) - 1
    (final_prob, final_state) = max((V[n][state], state) for state in states)

    return path[final_state], final_prob, V
  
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
