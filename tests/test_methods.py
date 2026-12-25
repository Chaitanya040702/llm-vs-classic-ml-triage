import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import sample
from llm import Echo
from methods import Retriever, parse, retrieval_prompt, zero_shot_prompt

LABELS = ["card_arrival", "card_not_working", "lost_or_stolen_card", "top_up_failed"]


def test_parse_handles_messy_replies():
    assert parse("card arrival", LABELS) == "card_arrival"
    assert parse("Topic: Lost or stolen card.", LABELS) == "lost_or_stolen_card"
    assert parse("top_up_failed", LABELS) == "top_up_failed"
    assert parse("card not workin", LABELS) == "card_not_working"
    assert parse("I think it's about the weather", LABELS) is None


def test_longest_topic_wins_when_one_contains_another():
    assert parse("card not working", ["card", "card_not_working"]) == "card_not_working"


def test_retrieval_prompt_only_offers_topics_from_examples():
    train = pd.DataFrame({"text": ["my card never came", "card has not arrived", "top up did not work"],
                          "category": ["card_arrival", "card_arrival", "top_up_failed"]})
    ex = Retriever(train).similar("where is my card", 2)
    p = retrieval_prompt("where is my card", ex)
    assert "- card arrival" in p and "top up failed" not in p
    assert parse(Echo()(p), LABELS) == "card_arrival"


def test_zero_shot_prompt_lists_every_topic():
    p = zero_shot_prompt("hello", LABELS)
    assert all(f"- {l.replace('_', ' ')}" in p for l in LABELS)


def test_sample_is_balanced_and_repeatable():
    df = pd.DataFrame({"text": [str(i) for i in range(40)], "category": ["a", "b"] * 20})
    s1, s2 = sample(df, 3), sample(df, 3)
    assert s1["category"].value_counts().tolist() == [3, 3] and s1.equals(s2)
