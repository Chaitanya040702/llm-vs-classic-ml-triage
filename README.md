# Can a free AI model sort customer messages better than a simple one?

Businesses are told to use AI for everything. This project tests that on a real task: sorting 770 customer messages into 77 topics. It compares a free open-source LLM with a simple model that trains in under a minute, and with a no-model baseline.

**Built with:** Python · scikit-learn · open-source LLM (Qwen2.5, run locally) · retrieval

> Practice project on a public dataset. Not client work.

![Accuracy by method](images/accuracy.png)

**Short answer: no.** The simple model got 93.0% right. The LLM got 36.4% when it only had the list of topics, and 87.5% when it was also shown similar past messages. It was also much slower. For this job I would use the simple model and send the messages it is unsure about to a person.

## Results

| Method | Sorted correctly | Typical time per message |
|---|---|---|
| Copy the topic of the most similar past message | 73.8% | Not timed |
| Simple model (TF-IDF + logistic regression) | **93.0%** | Under 0.001 seconds (sorted as one batch) |
| LLM, topic list only | 36.4% | 0.6 seconds |
| LLM + 10 similar past messages (retrieval) | 87.5% | 3.1 seconds |

The LLM is Qwen2.5-1.5B-Instruct, compressed to 4 bits (Q4_K_M) and run on a laptop processor with no GPU. Times are medians from that laptop. The simple model takes under a minute to train.

What I took from it:

- **Examples help a lot.** Showing the LLM 10 similar past messages took it from 36.4% to 87.5%. They also cut its choice from 77 topics to 10 at most, which makes the job easier.
- **It still lost to the simple model.** On 62 messages only the simple model was right. On 20 only the LLM was right.
- **The LLM isn't needed as a second opinion either.** When it agrees with the simple model (87% of messages), they are right 97.5% of the time. Taking the same number of messages the simple model is most confident about gives 97.0%, almost the same, without running an LLM.

## How the LLM gets help

Listing 77 topics and hoping is hard for a small model. So the second LLM method retrieves the 10 most similar past messages, shows them with their topics, and asks the model to choose among only those topics. The right topic is among the 10 retrieved messages 94.7% of the time, so that is the most this method can score. It reached 87.5%.

## Run it

```bash
pip install -r requirements.txt
python src/evaluate.py                  # baselines only, no AI model needed
```

To repeat the LLM test on a CPU, download `qwen2.5-1.5b-instruct-q4_k_m.gguf` (1.1 GB) from [Qwen's Hugging Face page](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) into `models/`. It took a bit over an hour on a laptop:

```bash
pip install llama-cpp-python
python src/evaluate.py --gguf models/qwen2.5-1.5b-instruct-q4_k_m.gguf --per-topic 10
python src/chart.py
```

There is also a GPU version, which I haven't tested yet. It runs on your own GPU or in [Google Colab](https://colab.research.google.com/github/Chaitanya040702/llm-vs-classic-ml-triage/blob/main/notebooks/run_llm_test.ipynb):

```bash
pip install transformers accelerate
python src/evaluate.py --hf Qwen/Qwen2.5-1.5B-Instruct --per-topic 10
python src/chart.py
```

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
- The LLM's reply is matched to a topic. A reply that matches none counts as wrong and is reported as "unusable": 3.6% of replies with the topic list only, 0.1% with examples.
- The LLM uses temperature 0, so the same input always gives the same answer.

## Limits

- One small model (1.5 billion parameters), in a compressed version. Larger, uncompressed or paid models may do better.
- One prompt per method. I didn't tune the wording.
- The simple model learned from about 10,000 labelled messages. With only a few labelled messages, the result could be different.
- 770 messages, so scores can move by about ±2 to 3 points with a different sample.
- English banking questions only.

## Data

Banking77: Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders*. [PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets), CC BY 4.0. Downloaded by the code, not stored here.
