import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from gensim.models import Word2Vec
from .preprocessing import tokenize


def fit_sparse(train_texts, kind="tfidf", ngram_range=(1, 2), max_features=50000):
    if kind == "bow":
        vec = CountVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=2
        )
    elif kind == "tfidf":
        vec = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=2,
            sublinear_tf=True
        )
    else:
        raise ValueError("kind must be 'bow' or 'tfidf'")

    X = vec.fit_transform(train_texts)
    return vec, X


def train_word2vec(train_texts, vector_size=100, seed=42):
    sentences = [tokenize(text) for text in train_texts]

    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=5,
        min_count=2,
        workers=1,
        sg=1,
        seed=seed,
        epochs=10
    )

    return model


def average_vectors(texts, model):
    dim = model.wv.vector_size
    X = np.zeros((len(texts), dim), dtype=np.float32)

    for i, text in enumerate(texts):
        words = [
            word for word in tokenize(text)
            if word in model.wv
        ]

        if words:
            X[i] = np.mean(
                [model.wv[word] for word in words],
                axis=0
            )

    return X
