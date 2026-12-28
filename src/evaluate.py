"""Compare the simple model with an LLM, with and without retrieved examples.

  python src/evaluate.py --gguf models/qwen2.5-1.5b-instruct-q4_k_m.gguf --per-topic 4
  python src/evaluate.py --hf Qwen/Qwen2.5-1.5B-Instruct --per-topic 10      (GPU)
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from data import load, sample
from methods import Classic, Retriever, parse, retrieval_prompt, zero_shot_prompt

ROOT = Path(__file__).resolve().parents[1]


def run(llm=None, per_topic=10, k=10, out=ROOT / "results", skip_zero_shot=False):
    """llm=None runs only the two methods that need no AI model."""
    train, test = load()
    msgs = sample(test, per_topic)
    labels = sorted(train["category"].unique())
    classic, retriever = Classic(train), Retriever(train)
    msgs["classic"] = classic.predict(msgs["text"])
    msgs["classic_confidence"] = classic.confidence(msgs["text"]).round(4)
    # Baseline: copy the topic of the single most similar past message. The LLM has to beat this.
    msgs["nearest_example"] = [retriever.similar(t, 1)["category"].iloc[0] for t in msgs["text"]]

    variants = {} if llm is None else {"llm_with_examples": lambda t: retrieval_prompt(t, retriever.similar(t, k))}
    if llm is not None and not skip_zero_shot:
        variants = {"llm_zero_shot": lambda t: zero_shot_prompt(t, labels), **variants}
    timing = {}
    for name, make_prompt in variants.items():
        answers, start = [], time.time()
        for i, text in enumerate(msgs["text"]):
            answers.append(llm(make_prompt(text)))
            if i % 25 == 0:
                print(f"{name}: {i}/{len(msgs)}", flush=True)
        timing[name] = (time.time() - start) / len(msgs)
        msgs[name + "_raw"] = answers
        msgs[name] = [parse(a, labels) for a in answers]

    # How often the right topic is among the retrieved examples at all: the ceiling for the retrieval variant
    msgs["answer_in_examples"] = [c in set(retriever.similar(t, k)["category"]) for t, c in zip(msgs["text"], msgs["category"])]
    out.mkdir(exist_ok=True)
    msgs.to_csv(out / "predictions.csv", index=False)
    metrics = summarise(msgs, ["nearest_example", "classic", *variants], timing)
    metrics.update(model=llm.name if llm else "none (baselines only)", messages=len(msgs), topics=len(labels), examples_shown=k,
                   answer_in_examples_pct=round(100 * msgs["answer_in_examples"].mean(), 1))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return msgs, metrics


def summarise(msgs, methods, timing):
    rows = {}
    for m in methods:
        rows[m] = {"accuracy_pct": round(100 * (msgs[m] == msgs["category"]).mean(), 1),
                   "unusable_answer_pct": round(100 * msgs[m].isna().mean(), 1),
                   "seconds_per_message": round(timing.get(m, 0), 2)}
    best = methods[-1] if methods[-1] != "classic" else "nearest_example"
    rows["both_agree"] = {"compares": f"classic and {best}"}
    agree = msgs["classic"] == msgs[best]
    rows["both_agree"].update({"share_pct": round(100 * agree.mean(), 1),
                          "accuracy_pct": round(100 * (msgs.loc[agree, "classic"] == msgs.loc[agree, "category"]).mean(), 1)})
    # Is agreement a better safety check than the simple model's own confidence? Compare on the same number of messages.
    sure = msgs.nlargest(int(agree.sum()), "classic_confidence")
    rows["classic_most_confident"] = {"share_pct": round(100 * len(sure) / len(msgs), 1),
                                      "accuracy_pct": round(100 * (sure["classic"] == sure["category"]).mean(), 1)}
    return {"methods": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf")
    ap.add_argument("--hf")
    ap.add_argument("--per-topic", type=int, default=10)
    ap.add_argument("--examples", type=int, default=10)
    ap.add_argument("--skip-zero-shot", action="store_true")
    a = ap.parse_args()
    if a.gguf:
        from llm import LlamaCpp
        model = LlamaCpp(a.gguf)
    elif a.hf:
        from llm import Transformers
        model = Transformers(a.hf)
    else:
        model = None  # baselines only
    print(json.dumps(run(model, a.per_topic, a.examples, skip_zero_shot=a.skip_zero_shot)[1], indent=2))
