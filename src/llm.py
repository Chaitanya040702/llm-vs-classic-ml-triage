"""Ways to run a free, open-source LLM. All return the model's text reply to a prompt."""


class LlamaCpp:
    """CPU, from a GGUF model file. pip install llama-cpp-python"""

    def __init__(self, path, threads=None):
        from llama_cpp import Llama
        self.llm = Llama(model_path=str(path), n_ctx=4096, n_threads=threads, verbose=False, seed=0)
        self.name = str(path).split("/")[-1]

    def __call__(self, prompt):
        out = self.llm.create_chat_completion([{"role": "user", "content": prompt}], temperature=0, max_tokens=16)
        return out["choices"][0]["message"]["content"]


class Transformers:
    """GPU, e.g. free Google Colab. pip install transformers torch accelerate"""

    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
        self.name = model_id

    def __call__(self, prompt):
        ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                           return_tensors="pt").to(self.model.device)
        out = self.model.generate(ids, max_new_tokens=16, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class Echo:
    """For tests only: answers with the first topic in the prompt's option list."""
    name = "echo (test)"

    def __call__(self, prompt):
        tail = prompt.split("from:\n")[-1] if "from:\n" in prompt else prompt.split("Topics:\n")[-1]
        return tail.splitlines()[0].lstrip("- ")
