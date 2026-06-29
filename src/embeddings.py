import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec

from .preprocessing import TEXT_COLUMNS


def build_tfidf_vectorizer(df, columns=None, max_features=5000, ngram_range=(1, 2)):
    columns = columns or TEXT_COLUMNS
    all_texts = []
    for col in columns:
        clean_col = f"{col}_clean"
        if clean_col in df.columns:
            all_texts.extend(df[clean_col].tolist())

    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    vectorizer.fit(all_texts)
    return vectorizer


def get_tfidf_embeddings(df, vectorizer, columns=None):
    columns = columns or TEXT_COLUMNS
    embeddings = {}
    for col in columns:
        clean_col = f"{col}_clean"
        if clean_col in df.columns:
            embeddings[col] = vectorizer.transform(df[clean_col])
    return embeddings


def train_word2vec(df, columns=None, vector_size=100, window=5, min_count=1, workers=4, epochs=20, sg=1):
    columns = columns or TEXT_COLUMNS
    all_tokens = []
    for col in columns:
        tok_col = f"{col}_tokens"
        if tok_col in df.columns:
            all_tokens.extend(df[tok_col].tolist())

    model = Word2Vec(
        sentences=all_tokens,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        epochs=epochs,
        sg=sg,
    )
    return model


def get_sentence_embedding(tokens, model):
    vectors = [model.wv[word] for word in tokens if word in model.wv]
    if len(vectors) == 0:
        return np.zeros(model.wv.vector_size)
    return np.mean(vectors, axis=0)


def get_w2v_embeddings(df, model, columns=None):
    columns = columns or TEXT_COLUMNS
    embeddings = {}
    for col in columns:
        tok_col = f"{col}_tokens"
        if tok_col in df.columns:
            vecs = df[tok_col].apply(lambda x: get_sentence_embedding(x, model))
            embeddings[col] = np.vstack(vecs.values)
    return embeddings
