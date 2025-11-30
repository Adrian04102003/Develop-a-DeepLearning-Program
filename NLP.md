# NLP Sentence Similarity Analysis with Gensim

This project demonstrates **sentence similarity computation** using pre-trained word embeddings from Gensim. It calculates cosine similarity between two sentences by averaging their word vectors.

## Overview

The [`sentence_similarity_gensim.py`](sentence_similarity_gensim.py) script uses the GloVe word embeddings model to:
1. Load pre-trained word vectors
2. Convert sentences into averaged feature vectors
3. Calculate cosine similarity between sentence pairs

## Getting Started

### Prerequisites

You need Python installed on your system. This project requires the following libraries:

| Library | Command |
| :--- | :--- |
| **Gensim** | `pip install gensim` |
| **SciPy** | `pip install scipy` |
| **NumPy** | `pip install numpy` |
| **NLTK** | `pip install nltk` |

### Installation

Install all dependencies at once using:

```bash
pip install -r requirements.txt
```

Or manually install the required packages listed above.

## Program Architecture

The script is organized into four main sections:

### 1. Model Loading and Setup
- Downloads and caches the GloVe model (`glove-wiki-gigaword-50` by default)
- Creates a vocabulary set from the model's index
- Automatically downloads NLTK's `punkt` tokenizer if needed

### 2. Feature Vector Calculation
The [`avg_feature_vector`](sentence_similarity_gensim.py) function:
- Tokenizes the input sentence using NLTK
- Looks up word vectors from the model for vocabulary words
- Averages all word vectors to create a single sentence representation

### 3. Similarity Calculation
The [`gensim_sent_sim`](sentence_similarity_gensim.py) function:
- Computes averaged vectors for both sentences
- Calculates **cosine distance** using SciPy's spatial distance module
- Converts distance to similarity: $\text{similarity} = 1 - \text{cosine distance}$

### 4. Execution
Demonstrates similarity calculation between two example sentences:
```
"I love to eat an ice cream"
"I love ice cream"
```

## Running the Program

Execute the script from your terminal:

```bash
python sentence_similarity_gensim.py
```

### Expected Output

```
--- Gensim Sentence Similarity Result ---
Sentence 1: "I love to eat an ice cream"
Sentence 2: "I love ice cream"
Similarity Score (Cosine Sim): 0.9234
```

## Model Configuration

The default model is `glove-wiki-gigaword-50` (50-dimensional embeddings):
- **Pros:** Lightweight (~70MB), fast loading, quick demo
- **Cons:** Lower accuracy than larger models

To use the original 300-dimensional Word2Vec model:
- Modify `MODEL_NAME` in the script to `'word2vec-google-news-300'`
- **Warning:** This model is 3.6GB and requires significant RAM

## How Similarity Works

The algorithm uses **cosine similarity** on averaged word embeddings:

$$\text{Cosine Similarity} = 1 - \frac{\mathbf{u} \cdot \mathbf{v}}{|\mathbf{u}| |\mathbf{v}|}$$

Where:
- $\mathbf{u}$ = averaged word vector for sentence 1
- $\mathbf{v}$ = averaged word vector for sentence 2
- Range: 0.0 (completely dissimilar) to 1.0 (identical)

## Error Handling

- **Empty vectors:** If a sentence contains no words in the model vocabulary, returns 0.0 similarity
- **Missing NLTK data:** Automatically downloads the `punkt` tokenizer
- **Model loading failures:** Displays detailed error messages and exits gracefully

## Limitations

- Simple averaging of word vectors ignores word order and context
- Out-of-vocabulary words are skipped
- Works best for semantically similar sentences rather than exact paraphrases

## Related Files

- [`word_sim_nltk.py`](word_sim_nltk.py) - WordNet-based word similarity using Wu-Palmer metric
- [`deeplearning.py`](deeplearning.py) - PyTorch CNN for MNIST classification
- [README2.md](README2.md) - Sentiment analysis and NLP preprocessing pipeline

## Additional Resources

- [Gensim Documentation](https://radimrehurek.com/gensim/)
- [GloVe Word Embeddings](https://nlp.stanford.edu/projects/glove/)
- [SciPy Spatial Distance](https://docs.scipy.org/doc/scipy/reference/spatial.distance.html)