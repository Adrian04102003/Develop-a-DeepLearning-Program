import gensim.downloader as api
from gensim.models import KeyedVectors
from scipy import spatial
import nltk
import numpy as np
import sys
import os

# --- 1. Model Loading and Setup ---

# Define the model name. 'word2vec-google-news-300' is large (3.6GB).
# We use 'glove-wiki-gigaword-50' (50-dimension embeddings) for a quick, runnable demo.
# If you want the original 300-dimension model, replace 'glove-wiki-gigaword-50'
# with 'word2vec-google-news-300' and ensure you have enough RAM and time for the download.
MODEL_NAME = 'glove-wiki-gigaword-50'
NUM_FEATURES = 50 # Must match the dimension of the loaded model

try:
    # This downloads the model to a local directory if it hasn't been already.
    # The result is a KeyedVectors object.
    print(f"Loading and caching Gensim model: {MODEL_NAME}...")
    model = api.load(MODEL_NAME)
    print("Model loaded successfully.")

    # The original code used model.wv.index2word, which is correct for older versions
    # or if the model was loaded differently. For models loaded via api.load(), 
    # model.index_to_key is the current standard.
    index2word_set = set(model.index_to_key)
except Exception as e:
    print(f"\n[ERROR] Could not load Gensim model: {MODEL_NAME}")
    print(f"Details: {e}")
    sys.exit(1)

# Ensure NLTK data is downloaded for tokenization
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    print("NLTK 'punkt' tokenizer not found. Attempting download...")
    nltk.download('punkt')

# --- 2. Feature Vector Calculation ---

def avg_feature_vector(sentence: str, model: KeyedVectors, num_features: int, index2word_set: set) -> np.ndarray:
    """
    Computes a single averaged feature vector for a sentence by averaging 
    the word embeddings of all words in the sentence.
    """
    # 1. Tokenize the sentence
    # list(filter(None, ...)) is a robust way to handle tokenization and empty strings
    words = list(filter(None, nltk.word_tokenize(sentence)))
    
    # Initialize the feature vector with zeros
    feature_vec = np.zeros((num_features,), dtype='float32')
    n_words = 0
    
    # 2. Sum the word vectors
    for word in words:
        # Check if the word is present in the vocabulary
        if word in index2word_set:
            n_words += 1
            # Access the vector from the model
            # Note: Accessing model[word] is correct for KeyedVectors
            feature_vec = np.add(feature_vec, model[word])
            
    # 3. Average the vectors (Divide by the number of found words)
    if n_words > 0:
        feature_vec = np.divide(feature_vec, n_words)
        
    return feature_vec

# --- 3. Similarity Calculation ---

def gensim_sent_sim(sent1: str, sent2: str) -> float:
    """
    Calculates the cosine similarity between two sentences using their 
    averaged Word2Vec feature vectors.
    """
    # Compute averaged vectors for both sentences
    s1_afv = avg_feature_vector(sent1, model=model, num_features=NUM_FEATURES,
                                index2word_set=index2word_set)
    s2_afv = avg_feature_vector(sent2, model=model, num_features=NUM_FEATURES,
                                index2word_set=index2word_set)

    # Check for empty vectors (sentences with no words in the model vocabulary)
    if not np.any(s1_afv) or not np.any(s2_afv):
        print("\nWarning: One or both sentences resulted in an empty feature vector.")
        return 0.0

    # Calculate Cosine Distance using SciPy spatial.distance
    cosine_distance = spatial.distance.cosine(s1_afv, s2_afv)
    
    # Cosine Similarity is 1 minus the Cosine Distance
    similarity = 1 - cosine_distance
    return similarity

# --- 4. Execution ---

# The original example sentences
sentence1 = "I love to eat an ice cream"
sentence2 = "I love ice cream"

similarity_score = gensim_sent_sim(sentence1, sentence2)

print("\n--- Gensim Sentence Similarity Result ---")
print(f"Sentence 1: \"{sentence1}\"")
print(f"Sentence 2: \"{sentence2}\"")
print(f"Similarity Score (Cosine Sim): {similarity_score:.4f}")