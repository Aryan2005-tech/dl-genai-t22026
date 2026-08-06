"""Text preprocessing utilities for MCQ data."""

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

for res in ['punkt', 'punkt_tab', 'stopwords', 'wordnet']:
    nltk.download(res, quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """Clean raw text: lowercase, remove URLs, HTML, non-alpha, extra spaces."""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize_text(text):
    """Tokenize, remove stop words and short tokens, lemmatize."""
    tokens = word_tokenize(text)
    return [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 1]


def clean_and_tokenize(text):
    """Clean then tokenize in one step."""
    return tokenize_text(clean_text(text))


def preprocess_dataframe(df, text_cols):
    """Apply cleaning and tokenization to specified columns, adding _clean and _tokens columns."""
    for col in text_cols:
        df[f'{col}_clean'] = df[col].apply(clean_text)
        df[f'{col}_tokens'] = df[col].apply(clean_and_tokenize)
    return df
