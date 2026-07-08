"""Train a Word2Vec model and convert reviews into vector representations (embeddings)."""
import numpy as np
from gensim.models import Word2Vec


def train_word2vec(sentences: list[list[str]], vector_size: int = 100) -> Word2Vec:
    """Train a Word2Vec model on the given sentences (lists of tokens)."""
    return Word2Vec(
        sentences,
        vector_size=vector_size,
        window=5,
        min_count=2,
        workers=4
    )


def document_vector(doc: list[str], w2v_model: Word2Vec, vector_size: int = 100) -> np.ndarray:
    """Compute the vector representation of a review as the average of its word embeddings."""
    vectors = []
    for word in doc:
        if word in w2v_model.wv:
            vectors.append(w2v_model.wv[word])

    if len(vectors) == 0:
        return np.zeros(vector_size)

    return np.mean(vectors, axis=0)


def build_dataset(
    documents: list[tuple[list[str], str]],
    w2v_model: Word2Vec,
    vector_size: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert the (tokens, label) list into X (features) and y (labels) arrays."""
    X = []
    y = []

    for tokens, label in documents:
        X.append(document_vector(tokens, w2v_model, vector_size))
        y.append(1 if label == 'pos' else 0)

    return np.array(X), np.array(y)