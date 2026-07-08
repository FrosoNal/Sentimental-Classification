"""Main program: sentiment classification on movie reviews using Word2Vec embeddings
and a Logistic Regression classifier."""
import random

from data_loader import download_requirements, load_documents
from embeddings import train_word2vec, build_dataset
from classifier import split_data, train_classifier, evaluate


def main():
    download_requirements()

    # 1. Load the dataset
    documents = load_documents()
    random.shuffle(documents)

    # 2. Train the Word2Vec model
    sentences = [doc[0] for doc in documents]
    w2v_model = train_word2vec(sentences, vector_size=100)

    # 3-4. Build the dataset (X, y) from the embeddings
    X, y = build_dataset(documents, w2v_model, vector_size=100)

    # 5. Split into training and testing sets
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)

    # 6. Train the classifier
    model = train_classifier(X_train, y_train)

    # 7. Evaluate the classifier
    results = evaluate(model, X_test, y_test)

    print("\n--- Confusion Matrix ---")
    print("TP (True Positives):", results["tp"])
    print("TN (True Negatives):", results["tn"])
    print("FP (False Positives):", results["fp"])
    print("FN (False Negatives):", results["fn"])
    print("Accuracy:", results["accuracy"])


if __name__ == "__main__":
    main()