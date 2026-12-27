"""The trained classifier, kept apart from the web page so it can be tested."""

import pickle
import re
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def load_model():
    with open(MODEL_DIR / "fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODEL_DIR / "tfidf.pkl", "rb") as f:
        tfidf = pickle.load(f)
    return model, tfidf


def clean_text(text):
    """Same cleaning as the training notebook. Stop words need no extra step:
    they are not in the saved vocabulary, so the vectorizer ignores them."""
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    return re.sub(r"[^a-zA-Z ]", "", text)


def score(text, model, tfidf, top=8):
    """Return the probability that `text` resembles the "real" training articles,
    and the words that moved the score most: (word, contribution) pairs, where a
    positive contribution pushes towards "real"."""
    row = tfidf.transform([clean_text(text)])
    probability = float(model.predict_proba(row)[0][1])
    names = tfidf.get_feature_names_out()
    weights = model.coef_[0]
    words = [(str(names[i]), float(v * weights[i])) for i, v in zip(row.indices, row.data)]
    words.sort(key=lambda w: abs(w[1]), reverse=True)
    return probability, words[:top]
