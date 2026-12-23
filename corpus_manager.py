import os
import nltk
import numpy as np
from nltk.corpus import brown

def load_brown_corpus():
    """
    Check if Brown corpus is available locally or as a numpy file.
    If not, download it and save as numpy file for future use.
    
    Returns:
        np.ndarray: Brown corpus tagged words as numpy array
        example : 
            [
                [
                    ('The', 'DET'), ('Fulton', 'NOUN'), ('County', 'NOUN'), ('Grand', 'ADJ')
                ],
                [
                    ('The', 'DET'), ('jury', 'NOUN'), ('further', 'ADV'), ('said', 'VERB'), ('in', 'ADP'), ('term-end', 'NOUN')
                ],
            ]
    """
    # Define the path for the numpy file
    np_file_path = r'./brown_tagged_words.npy'
    
    # Check if numpy file already exists
    if os.path.exists(np_file_path):
        print(f"Loading Brown corpus from numpy file: {np_file_path}")
        return np.load(np_file_path, allow_pickle=True)
    
    # If numpy file doesn't exist, check if Brown corpus is downloaded
    try:
        # Try accessing Brown corpus to see if it's already downloaded
        tagged_sents = brown.tagged_sents()  # You can also use 'wsj' or None for full tagset
        print("Brown corpus is already downloaded. Converting to numpy array...")
    except LookupError:
        # If Brown corpus is not downloaded, download it
        print("Brown corpus not found. Downloading...")
        nltk.download('brown')
        nltk.download('universal_tagset')  # optional: use universal POS tags
        tagged_sents = brown.tagged_sents()  # You can also use 'wsj' or None for full tagset
        print("Brown corpus downloaded successfully.")
    
    # Convert words to numpy array
    tagged_sents_array = np.array(list(tagged_sents), dtype=object)
    
    # Save words as numpy file for future use
    print(f"Saving Brown corpus as numpy file: {np_file_path}")
    np.save(np_file_path, tagged_sents_array)
    
    return tagged_sents_array