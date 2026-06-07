"""
NLP Preprocessing Module
Handles text cleaning, tokenization, lemmatization, and normalization.
"""

import re
import string
import logging
from typing import List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer

logger = logging.getLogger(__name__)


def download_nltk_data():
    """Download required NLTK datasets if not already present."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception as e:
                logger.warning(f"Could not download NLTK resource '{name}': {e}")


# Download on module import
download_nltk_data()

# Initialize tools
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()

try:
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    STOPWORDS = set()


def to_lowercase(text: str) -> str:
    """Convert text to lowercase."""
    return text.lower()


def remove_punctuation(text: str) -> str:
    """Remove all punctuation characters from text."""
    return text.translate(str.maketrans("", "", string.punctuation))


def remove_special_characters(text: str) -> str:
    """Remove special characters, keeping only alphanumerics and spaces."""
    return re.sub(r"[^a-zA-Z0-9\s]", "", text)


def remove_extra_whitespace(text: str) -> str:
    """Normalize whitespace: strip and collapse multiple spaces."""
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    """Tokenize text into a list of word tokens."""
    try:
        return word_tokenize(text)
    except Exception:
        return text.split()


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove common English stopwords from token list."""
    return [t for t in tokens if t not in STOPWORDS]


def lemmatize(tokens: List[str]) -> List[str]:
    """Lemmatize each token to its base form."""
    return [lemmatizer.lemmatize(t) for t in tokens]


def stem(tokens: List[str]) -> List[str]:
    """Apply Porter stemming to each token."""
    return [stemmer.stem(t) for t in tokens]


def preprocess_text(
    text: str,
    use_lemmatization: bool = True,
    use_stemming: bool = False,
    remove_stops: bool = True,
) -> str:
    """
    Full preprocessing pipeline.

    Steps:
        1. Lowercase
        2. Remove punctuation
        3. Remove special characters
        4. Tokenize
        5. Remove stopwords (optional)
        6. Lemmatize or stem (optional)
        7. Rejoin and normalize whitespace

    Args:
        text: Raw input string.
        use_lemmatization: Apply lemmatization if True.
        use_stemming: Apply stemming if True (overrides lemmatization).
        remove_stops: Remove stopwords if True.

    Returns:
        Cleaned, normalized string.
    """
    if not text or not isinstance(text, str):
        return ""

    text = to_lowercase(text)
    text = remove_punctuation(text)
    text = remove_special_characters(text)
    tokens = tokenize(text)

    if remove_stops:
        tokens = remove_stopwords(tokens)

    if use_stemming:
        tokens = stem(tokens)
    elif use_lemmatization:
        tokens = lemmatize(tokens)

    return remove_extra_whitespace(" ".join(tokens))


def preprocess_batch(texts: List[str], **kwargs) -> List[str]:
    """Apply preprocess_text to a list of strings."""
    return [preprocess_text(t, **kwargs) for t in texts]
