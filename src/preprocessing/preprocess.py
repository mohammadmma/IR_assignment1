import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import re


def _ensure_nltk_resources() -> None:
    """
    Download required NLTK data if not already present.
    Silent if already downloaded — safe to call every run.
    """
    resources = [
        ("tokenizers/punkt","punkt"),
        ("tokenizers/punkt_tab","punkt_tab"),
    ]
    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name, quiet=True)

_ensure_nltk_resources()

stemmer = PorterStemmer()


STOPWORDS_PATH = "dataset/stopwords.txt"

with open(STOPWORDS_PATH, "r", encoding="utf-8") as f:
    stopwords = set(word.strip().lower() for word in f)

print("Number of stopwords:", len(stopwords))

def preprocess(text):
# lowercase
    text = text.lower()

# replace numbers with NUM
    text = re.sub(r'\d+(\.\d+)?', ' NUM ', text)

# tokenize
    tokens = word_tokenize(text)

    cleaned_tokens = []

    for token in tokens:
# keep alphabetic words and NUM
        if not re.match(r'^[a-zA-Z]+$', token) and token != 'NUM':
            continue

# remove stopwords
        if token in stopwords:
            continue

# stemming
        if token != 'NUM':
            token = stemmer.stem(token)

        cleaned_tokens.append(token)

    return cleaned_tokens