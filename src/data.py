"""Banking77: 13,083 real customer messages to a bank, each labelled with one of 77 topics."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
DATA = Path(__file__).resolve().parents[1] / "data"


def load():
    DATA.mkdir(exist_ok=True)
    out = []
    for name in ["train.csv", "test.csv"]:
        if not (DATA / name).exists():
            urlretrieve(BASE + name, DATA / name)
        out.append(pd.read_csv(DATA / name))
    train, test = out
    seen = set(test["text"].str.lower().str.strip())
    train = train[~train["text"].str.lower().str.strip().isin(seen)].drop_duplicates("text")  # no test leaks
    return train.reset_index(drop=True), test


def sample(test, per_topic, seed=0):
    """The same number of messages from every topic, chosen at random but repeatable."""
    return test.groupby("category").sample(per_topic, random_state=seed).reset_index(drop=True)


def readable(label):
    return label.replace("_", " ")
