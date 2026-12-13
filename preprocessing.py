import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

_NLTK_READY = False
_STOPWORDS = None
_LEMMATIZER = None

def ensure_nltk():
    global _NLTK_READY, _STOPWORDS, _LEMMATIZER

    if _NLTK_READY:
        return

    packages = {
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
        "stopwords": "corpora/stopwords"
    }

    for package, resource in packages.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)

    _STOPWORDS = set(stopwords.words("english")) - {
        "no", "not", "nor", "never"
    }
    _LEMMATIZER = WordNetLemmatizer()
    _NLTK_READY = True


def clean_text(text, remove_stopwords=False, lemmatize=False):
    ensure_nltk()

    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)

    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", text)

    if remove_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]

    if lemmatize:
        tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def tokenize(text):
    return clean_text(text).split()
