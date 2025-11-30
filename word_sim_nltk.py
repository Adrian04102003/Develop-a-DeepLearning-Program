import nltk
from nltk.corpus import wordnet
import sys

def check_nltk_data(corpus_name):
    """Checks if a specific NLTK corpus is downloaded and prompts for download if not."""
    try:
        nltk.data.find(f'corpora/{corpus_name}')
        return True
    except nltk.downloader.DownloadError:
        print(f"The '{corpus_name}' corpus is not downloaded.")
        print("Attempting to download now...")
        try:
            nltk.download(corpus_name)
            return True
        except Exception as e:
            print(f"Error downloading {corpus_name}: {e}")
            return False

def calculate_word_similarity():
    """Calculates the Wu-Palmer similarity between two WordNet synsets."""
    
    # Check for required corpus
    if not check_nltk_data('wordnet'):
        print("Exiting program. Cannot proceed without the WordNet corpus.")
        sys.exit(1)

    # Define the synsets (WordNet entries). 
    # The format is 'word.part_of_speech.sense_number'
    # 'n' is for noun, 'v' is for verb, 'a' for adjective, etc.
    try:
        # Example 1: Two related mammals (should have a relatively high similarity)
        w1 = wordnet.synset('dog.n.01')
        w2 = wordnet.synset('cat.n.01')
        similarity_score = w1.wup_similarity(w2)
        
        print(f"Synset 1: {w1.name()} ({w1.definition()})")
        print(f"Synset 2: {w2.name()} ({w2.definition()})")
        print(f"\nWu-Palmer Similarity between 'dog' and 'cat': {similarity_score:.4f}")
        
    except nltk.corpus.wordnet.WordNetError as e:
        print(f"Error accessing WordNet synsets: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    # --- Setup Instruction ---
    # Make sure to install NLTK: pip install nltk
    # The script will prompt for the 'wordnet' download if missing.
    calculate_word_similarity()