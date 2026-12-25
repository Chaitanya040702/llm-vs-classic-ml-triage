# Can a free AI model sort customer messages better than a simple one?

Businesses are told to use AI for everything. This project tests that on a real task: sorting 770 customer messages into 77 topics. It compares a free open-source LLM with a simple model that trains in seconds, and with a no-model baseline.

**Built with:** Python · scikit-learn · open-source LLM (Qwen2.5, run locally) · retrieval

> Practice project on a public dataset. Not client work.

![Accuracy by method](images/accuracy.png)

## Results so far

| Method | Sorted correctly | Needs |
|---|---|---|
| Copy the topic of the most similar past message | 73.8% | Nothing to train |
| Simple model (TF-IDF + logistic regression) | **93.0%** | Seconds to train on a laptop |
| LLM, topic list only | Not run yet | Free GPU (Google Colab) |
| LLM + 10 similar past messages (retrieval) | Not run yet | Free GPU (Google Colab) |

**The LLM part hasn't been run yet.** It needs a GPU. The [Colab notebook](notebooks/run_llm_test.ipynb) runs it for free in about 20 minutes. The results will be added here when it has run.

Two things are already clear:

- **The bar is high.** The LLM has to beat 93% to be worth its cost and slowness.
- **Agreement is a useful safety check.** When the simple model and the copy-the-nearest-message baseline agree (74% of messages), they are right 97.9% of the time. Disagreements could go to a person.

## How the LLM gets help

Listing 77 topics and hoping is hard for a small model. So the second LLM method retrieves the 10 most similar past messages, shows them with their topics, and asks the model to choose among only those topics. The right topic is among the 10 retrieved messages 94.7% of the time, so that is the most this method can score.

## Run it

```bash
pip install -r requirements.txt
python src/evaluate.py                  # baselines only, no AI model needed
```

With a GPU, or in [Google Colab](https://colab.research.google.com/github/Chaitanya040702/llm-vs-classic-ml-triage/blob/main/notebooks/run_llm_test.ipynb):

```bash
pip install transformers accelerate
python src/evaluate.py --hf Qwen/Qwen2.5-1.5B-Instruct --per-topic 10
python src/chart.py
```

On a CPU with a GGUF model file: `pip install llama-cpp-python`, then `python src/evaluate.py --gguf models/<file>.gguf --per-topic 4`.

## What's in here

| Path | What it does |
|---|---|
| [`src/methods.py`](src/methods.py) | The simple model, the retriever, both prompts and the answer parser |
| [`src/llm.py`](src/llm.py) | Two ways to run a free model: CPU (llama.cpp) or GPU (transformers) |
| [`src/evaluate.py`](src/evaluate.py) | Runs every method on the same 770 messages and saves the results |
| [`results/`](results) | Every prediction, and a summary of the scores |
| [`tests/`](tests) | Checks that answers are parsed correctly and the sample is balanced |

## How it's kept fair

- Every method sees the same 770 test messages: 10 from each topic, picked at random with a fixed seed.
- Six training messages that also appear in the test file are removed, so nothing is tested on what it learned from.
- The LLM's reply is matched to a topic. A reply that matches none counts as wrong and is reported as "unusable".
- The LLM uses temperature 0, so the same input always gives the same answer.

## Limits

- One small model (1.5 billion parameters). Larger or paid models may do better.
- 770 messages, so scores can move by about ±2 points with a different sample.
- English banking questions only.

## Data

Banking77: Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders*. [PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets), CC BY 4.0. Downloaded by the code, not stored here.
