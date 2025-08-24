import re
from typing import List
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, word_tokenize

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"[\w\.-]+@[\w\.-]+")
_NON_WORD = re.compile(r"[^a-zA-Z\s]")
_MULTI_SPACE = re.compile(r"\s+")

_lemmatizer = WordNetLemmatizer()
_stopwords = set(stopwords.words("english"))

_POS_MAP = {
    "J": wordnet.ADJ,
    "V": wordnet.VERB,
    "N": wordnet.NOUN,
    "R": wordnet.ADV,
}

def _wn_pos(treebank_tag: str):
    return _POS_MAP.get(treebank_tag[0], wordnet.NOUN)

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = text.lower()
    text = _NON_WORD.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text).strip()
    return text

def tokenize_lemmatize(text: str) -> List[str]:
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in _stopwords and len(t) > 2]
    tagged = pos_tag(tokens)
    lemmas = [_lemmatizer.lemmatize(tok, _wn_pos(pos)) for tok, pos in tagged]
    return lemmas

def normalize(text: str) -> str:
    return " ".join(tokenize_lemmatize(clean_text(text)))
