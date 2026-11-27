"""Non-LLM baselines that any fine-tuned Qwen result must beat."""
from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def gc_fraction(seqs) -> np.ndarray:
    return np.array([[sum(c in "GC" for c in s) / len(s)] for s in seqs])


def fit_baselines(train_seq, train_y, seed: int = 3407) -> dict:
    """Majority class, GC-content-only LR, 1-6-mer count LR."""
    models = {}
    models["majority"] = DummyClassifier(strategy="most_frequent").fit(
        np.zeros((len(train_y), 1)), train_y)
    gc = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    gc.fit(gc_fraction(train_seq), train_y)
    models["gc_logreg"] = gc
    kmer = make_pipeline(
        CountVectorizer(analyzer="char", ngram_range=(1, 6), lowercase=False),
        LogisticRegression(max_iter=2000, C=0.1, random_state=seed))
    kmer.fit(train_seq, train_y)
    models["kmer1-6_logreg"] = kmer
    return models


def predict_baseline(name: str, model, seqs):
    if name == "majority":
        x = np.zeros((len(seqs), 1))
        pred = model.predict(x)
        return pred, np.full(len(seqs), float(pred[0]))
    x = gc_fraction(seqs) if name == "gc_logreg" else seqs
    score = model.predict_proba(x)[:, 1]
    return (score >= 0.5).astype(int), score
