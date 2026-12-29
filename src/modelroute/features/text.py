"""Features available before choosing a model."""
import re
import string

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def structural(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected non-empty prompt text")
    words = re.findall(r"\w+", text)
    sentences = re.split(r"[!?。！？]+|\.(?!\d)", text)
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": sum(bool(s.strip()) for s in sentences),
        "mean_word_length": sum(map(len, words)) / max(1, len(words)),
        "numbers": len(re.findall(r"\d+(?:\.\d+)?", text)),
        "math_symbols": len(re.findall(r"[=+*/^%×÷√<>−]|\d\s*-(?=\s*\d)", text)),
        "math_terms": len(re.findall(r"\b(?:sum|solve|calculate|equation|ratio|percent|product|integral)\b", text, re.I)),
        "code_fences": text.count("\x60\x60\x60"),
        "code_terms": len(re.findall(r"\b(?:def|import|return|class|function|python|sql|javascript|code)\b", text, re.I)),
        "punctuation": sum(c in string.punctuation for c in text),
        "line_breaks": text.count("\n"),
        "list_markers": len(re.findall(r"(?m)^[ \t]*(?:[-*]|(?:\d+|[A-Z])[.)])\s", text)),
        "question_marks": text.count("?") + text.count("？"),
        "question_words": len(re.findall(r"\b(?:who|what|where|when|why|which|how)\b", text, re.I)),
        "instruction_terms": len(re.findall(r"\b(?:write|explain|choose|select|answer|print|give|list|describe|summarize|translate|generate|find)\b", text, re.I)),
    }


def extract(texts):
    return pd.DataFrame.from_records(map(structural, texts)).astype(np.float32)


def fit_tfidf(train_text):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000,
                           sublinear_tf=True, norm="l2", dtype=np.float32).fit(train_text)
