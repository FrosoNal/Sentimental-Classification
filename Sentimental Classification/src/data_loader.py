"""Load and tokenize movie reviews (positive/negative)."""
import nltk
from nltk.corpus import movie_reviews
from nltk.tokenize import word_tokenize


def download_requirements():
    """Download the required NLTK resources."""
    nltk.download('movie_reviews')
    nltk.download('punkt')


def load_documents() -> list[tuple[list[str], str]]:
    """Return a list of (tokens, label) pairs for each review.
    The label is either 'pos' or 'neg'."""
    documents = []

    for fileid in movie_reviews.fileids():
        words = movie_reviews.raw(fileid)
        tokens = word_tokenize(words.lower())
        documents.append((tokens, fileid.split('/')[0]))  # pos / neg

    return documents