import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


def download_nltk_resources():
    for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
        nltk.download(resource, quiet=True)


TEXT_COLUMNS = ["prompt", "A", "B", "C", "D", "E"]


def handle_missing_data(df, columns=None):
    columns = columns or TEXT_COLUMNS
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].fillna("")
    return df


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


_stop_words = None
_lemmatizer = None


def _get_stop_words():
    global _stop_words
    if _stop_words is None:
        _stop_words = set(stopwords.words("english"))
    return _stop_words


def _get_lemmatizer():
    global _lemmatizer
    if _lemmatizer is None:
        _lemmatizer = WordNetLemmatizer()
    return _lemmatizer


def tokenize_text(text):
    stop_words = _get_stop_words()
    lemmatizer = _get_lemmatizer()
    tokens = word_tokenize(text)
    tokens = [
        lemmatizer.lemmatize(t)
        for t in tokens
        if t not in stop_words and len(t) > 1
    ]
    return tokens


def clean_and_tokenize(text):
    return tokenize_text(clean_text(text))


def preprocess_dataframe(df, columns=None):
    columns = columns or TEXT_COLUMNS
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[f"{col}_clean"] = df[col].apply(clean_text)
            df[f"{col}_tokens"] = df[col].apply(clean_and_tokenize)
    return df
