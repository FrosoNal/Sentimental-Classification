## Sentimental Classification Analysis

## Description
It covers two core NLP tasks: statistical language modeling with n-grams and sentiment classification using dense word embeddings.

## Part A: N-gram Language Modeling
Implementation of a language model trained on the NLTK `gutenberg` corpus.
- **Methodology**: Tokenization and sentence splitting were performed, followed by the addition of `<s>` and `</s>` boundary tokens .
- **Models**: Calculated frequency distributions for Unigrams, Bigrams, Trigrams, and Tetragrams using Maximum Likelihood Estimation (MLE).
- **Generation**: The model generates 5 distinct sentences for each n-gram level to demonstrate contextual coherence.

## Part B: Sentiment Analysis
Classification of movie reviews into positive and negative categories using the `movie_reviews` dataset.
- **Word Embeddings**: Used `Gensim` to train a `Word2Vec` model (vector_size=100) to obtain dense vector representations of the vocabulary.
- **Feature Extraction**: Reviews are represented by the mean vector (mean pooling) of their constituent word vectors.
- **Classification**: A `LogisticRegression` classifier was trained on the document vectors to distinguish between sentiments.
- **Evaluation**: The model performance is evaluated using a confusion matrix and accuracy score.

## How to Run
1. Ensure the required libraries are installed:
   ```bash
   pip install nltk gensim scikit-learn numpy
