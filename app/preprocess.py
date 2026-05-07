"""
preprocess.py
=============
Handles all text cleaning and normalization before feeding into the model.

WHY THIS MATTERS:
  Raw news text is messy — HTML tags, punctuation, numbers, stopwords.
  Cleaning it gives the model a consistent, meaningful signal to learn from.
"""

import re
import string

# ── NLTK (optional — falls back gracefully if not available) ─────────────────
try:
    import nltk
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    from nltk.corpus import stopwords as _nltk_sw
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    _NLTK_AVAILABLE = True
except Exception:
    _NLTK_AVAILABLE = False


# ── Hardcoded English Stopwords ───────────────────────────────────────────────
# We bundle these so the app works WITHOUT a network connection.
# This is a best-practice for production NLP systems.
_BUILTIN_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "ain", "all", "am",
    "an", "and", "any", "are", "aren", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can",
    "couldn", "d", "did", "didn", "do", "does", "doesn", "doing", "don",
    "down", "during", "each", "few", "for", "from", "further", "get", "got",
    "had", "hadn", "has", "hasn", "have", "haven", "having", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
    "in", "into", "is", "isn", "it", "its", "itself", "just", "ll", "m",
    "ma", "me", "mightn", "more", "most", "mustn", "my", "myself", "needn",
    "now", "o", "of", "off", "on", "once", "only", "or", "other", "our",
    "ours", "ourselves", "out", "over", "own", "re", "s", "same", "shan",
    "she", "should", "shouldn", "so", "some", "such", "t", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "us", "ve", "very", "was", "wasn", "we", "were", "weren", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "won",
    "would", "wouldn", "y", "you", "your", "yours", "yourself", "yourselves",
    "said", "says", "according", "also", "may", "one", "two", "like",
    "new", "could", "would", "year", "years", "percent", "says", "told",
}

# Use NLTK stopwords if available, otherwise use our builtin set
if _NLTK_AVAILABLE:
    try:
        from nltk.corpus import stopwords as _nltk_sw
        _RAW_STOPWORDS = set(_nltk_sw.words("english"))
    except Exception:
        _RAW_STOPWORDS = _BUILTIN_STOPWORDS
else:
    _RAW_STOPWORDS = _BUILTIN_STOPWORDS

# ── Constants ────────────────────────────────────────────────────────────────

# Words that carry STRONG fake-news signal — keep them even if they're stopwords
IMPORTANT_WORDS = {
    "not", "no", "never", "fake", "real", "false", "true",
    "breaking", "shocking", "secret", "hoax", "exclusive",
}

# Remove truly uninformative stopwords but keep signal words
FILTERED_STOP_WORDS = _RAW_STOPWORDS - IMPORTANT_WORDS


# ── Stemmer / Lemmatizer (fallback to simple strip if NLTK unavailable) ───────
class _SimpleStemmer:
    """Minimal stemmer fallback that strips common English suffixes."""
    _suffixes = ["ing", "tion", "ness", "ment", "ly", "ed", "er", "est"]
    def stem(self, word):
        for s in self._suffixes:
            if word.endswith(s) and len(word) - len(s) > 3:
                return word[: -len(s)]
        return word

    def lemmatize(self, word, pos="n"):
        return self.stem(word)


def _try_wordnet():
    try:
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        lem.lemmatize("running")  # force corpus load
        return lem
    except Exception:
        return _SimpleStemmer()

def _try_porter():
    try:
        from nltk.stem import PorterStemmer
        return PorterStemmer()
    except Exception:
        return _SimpleStemmer()

stemmer    = _try_porter()
lemmatizer = _try_wordnet()


# ── Main Cleaning Function ────────────────────────────────────────────────────

def clean_text(text: str, use_stemming: bool = False) -> str:
    """
    Full pipeline: clean → normalize → remove noise → stem/lemmatize.

    Args:
        text         : Raw input string (headline or article)
        use_stemming : If True, apply stemming (faster). Otherwise lemmatize.

    Returns:
        Cleaned string ready for TF-IDF vectorization.

    Example:
        >>> clean_text("SHOCKING: Scientists PROVE vaccines cause autism!!!")
        'shocking scientists prove vaccines cause autism'
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase everything
    text = text.lower()

    # 2. Remove URLs  (http://..., www....)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # 3. Remove HTML tags (<b>, </p>, etc.)
    text = re.sub(r"<[^>]+>", " ", text)

    # 4. Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # 5. Remove numbers (they rarely carry semantic meaning for classification)
    text = re.sub(r"\d+", " ", text)

    # 6. Remove punctuation (keep spaces)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))

    # 7. Collapse multiple whitespace into one
    text = re.sub(r"\s+", " ", text).strip()

    # 8. Tokenize
    tokens = text.split()

    # 9. Remove stopwords (but keep signal words)
    tokens = [t for t in tokens if t not in FILTERED_STOP_WORDS]

    # 10. Stem OR Lemmatize
    if use_stemming:
        tokens = [stemmer.stem(t) for t in tokens]
    else:
        tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def extract_features(text: str) -> dict:
    """
    Extract handcrafted features to SUPPLEMENT the TF-IDF vector.
    These catch patterns TF-IDF might miss.

    Returns a dict of numeric features (used in the enhanced model).
    """
    raw = text if isinstance(text, str) else ""

    # Clickbait signals
    exclamation_count = raw.count("!")
    question_count = raw.count("?")
    caps_ratio = sum(1 for c in raw if c.isupper()) / max(len(raw), 1)
    caps_words = len([w for w in raw.split() if w.isupper() and len(w) > 1])

    # Sensational trigger words
    trigger_words = [
        "breaking", "shocking", "exclusive", "secret", "hoax",
        "bombshell", "exposed", "mainstream media", "they don't want",
        "wake up", "share before deleted", "censored",
    ]
    trigger_count = sum(1 for t in trigger_words if t in raw.lower())

    # Text length (fake news is often very short/very long)
    word_count = len(raw.split())

    return {
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "caps_ratio": round(caps_ratio, 4),
        "caps_words": caps_words,
        "trigger_count": trigger_count,
        "word_count": word_count,
    }
