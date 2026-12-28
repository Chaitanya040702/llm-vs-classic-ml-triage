"""The three ways of sorting a message that this project compares."""
import difflib
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import linear_kernel
from sklearn.pipeline import make_pipeline

from data import readable


class Classic:
    """A simple model: letter-pieces of words (TF-IDF) and logistic regression."""

    def __init__(self, train):
        self.model = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
            LogisticRegression(C=20, max_iter=500)).fit(train["text"], train["category"])

    def predict(self, texts):
        return list(self.model.predict(texts))

    def confidence(self, texts):
        """How sure the model is of its chosen topic, from 0 to 1."""
        return self.model.predict_proba(texts).max(axis=1)


class Retriever:
    """Finds the training messages most similar to a new one."""

    def __init__(self, train):
        self.train = train
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(train["text"])

    def similar(self, text, k):
        scores = linear_kernel(self.vec.transform([text]), self.matrix)[0]
        return self.train.iloc[np.argsort(-scores)[:k]]


def zero_shot_prompt(text, labels):
    topics = "\n".join(f"- {readable(l)}" for l in labels)
    return (f"You sort customer messages for a bank. Pick the one topic that fits the message best.\n\n"
            f"Topics:\n{topics}\n\nMessage: {text}\n\nReply with the topic only, exactly as written above.")


def retrieval_prompt(text, examples):
    """Show the model similar past messages with their topics, and ask it to choose among those topics."""
    shots = "\n".join(f"Message: {t}\nTopic: {readable(c)}" for t, c in zip(examples["text"], examples["category"]))
    options = "\n".join(f"- {readable(l)}" for l in dict.fromkeys(examples["category"]))
    return (f"You sort customer messages for a bank. Here are similar past messages and their topics:\n\n{shots}\n\n"
            f"Choose the one topic that fits the new message best, from:\n{options}\n\n"
            f"New message: {text}\n\nReply with the topic only, exactly as written above.")


def parse(answer, labels):
    """Turn the model's reply into one valid topic, or None if it can't be matched."""
    by_text = {readable(l): l for l in labels}
    clean = re.sub(r"[^a-z0-9 ]", " ", answer.lower().replace("_", " ")).strip()
    clean = re.sub(r"^(topic )?", "", " ".join(clean.split()))
    if clean in by_text:
        return by_text[clean]
    for t in sorted(by_text, key=len, reverse=True):  # the reply contains a topic, e.g. "Topic: card arrival."
        if re.search(rf"\b{re.escape(t)}\b", clean):
            return by_text[t]
    close = difflib.get_close_matches(clean, list(by_text), n=1, cutoff=0.85)
    return by_text[close[0]] if close else None
