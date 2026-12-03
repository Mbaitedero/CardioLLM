"""Text preprocessing for the sparse (lexical) retriever: the TP1/TP4 pipeline adapted to cardiology.

IMPORTANT: this file is also copied into notebooks/04_text_representations_retrieval.ipynb,
where every option below was evaluated (ablation on the dev queries). Keep both identical.

Pipeline, in order
    1. HTML unescape and tag removal
    2. lowercasing
    3. tokenisation on letters and digits
    4. domain normalisation (the TP4 "SMS slang" step, here medical abbreviations and
       British spellings): afib -> atrial fibrillation, bp -> blood pressure, ischaemia -> ischemia
    5. stopword removal (NLTK English list, negations kept: "no", "not", "nor")
    6. lemmatisation (WordNet) or stemming (Porter), optional

Dense retrievers (sentence-transformers) do NOT use this: they need the raw text.
"""

from __future__ import annotations

import html
import logging
import re
from functools import lru_cache

log = logging.getLogger(__name__)

ABBREVIATIONS = {
    "afib": "atrial fibrillation", "af": "atrial fibrillation",
    "bp": "blood pressure", "hbp": "high blood pressure", "htn": "hypertension",
    "mi": "myocardial infarction", "ami": "acute myocardial infarction",
    "ecg": "electrocardiogram", "ekg": "electrocardiogram", "echo": "echocardiogram",
    "chf": "congestive heart failure", "hf": "heart failure",
    "cad": "coronary artery disease", "chd": "coronary heart disease", "cvd": "cardiovascular disease",
    "lvh": "left ventricular hypertrophy", "svt": "supraventricular tachycardia",
    "vt": "ventricular tachycardia", "vf": "ventricular fibrillation",
    "pvc": "premature ventricular contraction", "dvt": "deep vein thrombosis",
    "tia": "transient ischemic attack", "hr": "heart rate", "bpm": "beats per minute",
    "cabg": "coronary artery bypass graft", "pci": "percutaneous coronary intervention",
}
SPELLINGS = {  # British -> American, MedQuAD and most sources use American spelling
    "ischaemia": "ischemia", "ischaemic": "ischemic", "oedema": "edema", "anaemia": "anemia",
    "haemorrhage": "hemorrhage", "haemorrhagic": "hemorrhagic", "oesophagus": "esophagus",
    "paediatric": "pediatric", "haemoglobin": "hemoglobin", "cardiomyopathies": "cardiomyopathy",
}
NEGATIONS = {"no", "not", "nor"}
_TAG_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def _stopwords() -> frozenset[str]:
    try:
        from nltk.corpus import stopwords

        try:
            words = stopwords.words("english")
        except LookupError:
            import nltk

            nltk.download("stopwords", quiet=True)
            words = stopwords.words("english")
    except Exception:  # NLTK data unavailable (offline): scikit-learn's list is close enough
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        log.warning("NLTK stopwords unavailable, using scikit-learn's English list")
        words = ENGLISH_STOP_WORDS
    return frozenset(words) - NEGATIONS


@lru_cache(maxsize=1)
def _lemmatizer():
    try:
        from nltk.stem import WordNetLemmatizer

        lem = WordNetLemmatizer()
        try:
            lem.lemmatize("arteries")
        except LookupError:
            import nltk

            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            lem.lemmatize("arteries")
        return lem
    except Exception:
        log.warning("WordNet unavailable: lemmatisation disabled")
        return None


@lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem import PorterStemmer

    return PorterStemmer()


def preprocess(
    text: str,
    remove_stop: bool = True,
    lemmatize: bool = True,
    stem: bool = False,
    expand_abbrev: bool = True,
) -> list[str]:
    """Turn raw text into a list of normalised tokens."""
    text = _TAG_RE.sub(" ", html.unescape(str(text))).lower()
    tokens = _TOKEN_RE.findall(text)
    if expand_abbrev:
        tokens = " ".join(ABBREVIATIONS.get(t, SPELLINGS.get(t, t)) for t in tokens).split()
    if remove_stop:
        stop = _stopwords()
        tokens = [t for t in tokens if t not in stop]
    if stem:
        st = _stemmer()
        tokens = [st.stem(t) for t in tokens]
    elif lemmatize:
        lem = _lemmatizer()
        if lem is not None:
            tokens = [lem.lemmatize(t) for t in tokens]
    return tokens
