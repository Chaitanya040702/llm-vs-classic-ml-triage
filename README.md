# Case study: should a support team use a free AI model to sort its messages?

**Technology choice · Customer service**

> Practice project on a public dataset. Not client work.

## The answer

**No. For this job a simple model is more accurate and much faster. Send the messages it is unsure about to a person.**

- **The simple model won,** with 93.0% right against 87.5% for the best LLM setup.
- **It was also much faster.** The LLM took 3.1 seconds a message.
- **The LLM doesn't help as a second opinion either.**

## The business question

Businesses are told to use AI for everything. Is it worth it for sorting customer messages by topic? I broke that into three questions:

1. Which method sorts more messages correctly?
2. Which one is quick enough to use?
3. If the LLM loses, is it still useful as a second check?

## What I found

I tested each method on the same 770 customer messages, across 77 topics.

![Accuracy by method](images/accuracy.png)

### 1. The simple model is the most accurate

| Method | Sorted correctly | Typical time per message |
|---|---|---|
| Copy the topic of the most similar past message | 73.8% | Not timed |
| **Simple model (TF-IDF + logistic regression)** | **93.0%** | Under 0.001 seconds (sorted as one batch) |
| LLM, topic list only | 36.4% | 0.6 seconds |
| LLM + 10 similar past messages (retrieval) | 87.5% | 3.1 seconds |

Examples help the LLM a lot: showing it 10 similar past messages took it from 36.4% to 87.5%. They also cut its choice from 77 topics to 10 at most, which makes the job easier. It still lost. On 62 messages only the simple model was right, and on 20 only the LLM was right.

### 2. The simple model is far quicker

It trains in under a minute and sorts a message in under 0.001 seconds. Times are medians from a laptop with no GPU.

### 3. The LLM adds nothing as a second check

When it agrees with the simple model (87% of messages), they are right 97.5% of the time. Taking the same number of messages the simple model is most confident about gives 97.0%, almost the same, without running an LLM.

## The options

| Option | For | Against |
|---|---|---|
| LLM on its own | Works without labelled messages | 36.4% right |
| LLM shown similar past messages | 87.5% right | Slower, less accurate, and it needs labelled messages too |
| **Simple model, with a person for unsure messages (my pick)** | 93.0% right and very fast | Needs labelled past messages |

## What I recommend

1. Start with the simple model. [This project](https://github.com/Chaitanya040702/customer-message-sorter) shows how to pass unsure messages to a person.
2. Test a larger LLM only if there are few labelled messages or the simple model falls short.
3. Whatever the choice, compare it with a simple method on the same messages first.

## Risks

| Risk | What it could change | How to check |
|---|---|---|
| I tested one small model (1.5 billion parameters), in a compressed version | Larger, uncompressed or paid models may do better | Run the same test on them |
| One prompt per method, and I didn't tune the wording | The LLM could gain a little | Try several prompts |
| The simple model learned from about 10,000 labelled messages | With only a few, the result could be different | Repeat with fewer examples |
| 770 messages, so scores can move by about ±2 to 3 points with a different sample | A close result could flip | Test on more messages |
| English banking questions only | Other businesses may differ | Use the team's own messages |

## How I did it

The LLM is Qwen2.5-1.5B-Instruct, compressed to 4 bits (Q4_K_M) and run on a laptop processor.

**How the LLM gets help:** Listing 77 topics and hoping is hard for a small model. So the second LLM method retrieves the 10 most similar past messages, shows them with their topics, and asks the model to choose among only those topics. The right topic is among the 10 retrieved messages 94.7% of the time, so that is the most this method can score. It reached 87.5%.

**How it's kept fair:**

- Every method sees the same 770 test messages: 10 from each topic, picked at random with a fixed seed.
- Six training messages that also appear in the test file are removed, so nothing is tested on what it learned from.
- The LLM's reply is matched to a topic. A reply that matches none counts as wrong and is reported as "unusable": 3.6% of replies with the topic list only, 0.1% with examples.
- The LLM uses temperature 0, so the same input always gives the same answer.

## Files

| Path | What it does |
|---|---|
| [`src/methods.py`](src/methods.py) | The simple model, the retriever, both prompts and the answer parser |
| [`src/llm.py`](src/llm.py) | Two ways to run a free model: CPU (llama.cpp) or GPU (transformers) |
| [`src/evaluate.py`](src/evaluate.py) | Runs every method on the same 770 messages and saves the results |
| [`results/`](results) | Every prediction, and a summary of the scores |
| [`tests/`](tests) | Checks that answers are parsed correctly and the sample is balanced |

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

## Data

Banking77: Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders*. [PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets), CC BY 4.0. Downloaded by the code, not stored here.
