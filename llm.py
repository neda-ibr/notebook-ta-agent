"""Model backends for the TA agent: local MLX, any OpenAI-compatible server, or a dry run."""
import json
import re
from pathlib import Path


class LocalLLM:
    def __init__(self, model_id, max_tokens=4096):
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler
        import mlx.core as mx

        mx.random.seed(0)
        self.model, self.tok = load(model_id)
        self.sampler = make_sampler(temp=0.6, top_p=0.95, top_k=20)
        self.max_tokens = max_tokens

    def chat(self, system, user, think=True):
        """Return (reply text, {prompt_tokens, completion_tokens})."""
        from mlx_lm import stream_generate

        prompt = self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True, tokenize=False, enable_thinking=think,
        )
        text, last = "", None
        for last in stream_generate(self.model, self.tok, prompt, max_tokens=self.max_tokens, sampler=self.sampler):
            text += last.text
        return text, dict(prompt_tokens=last.prompt_tokens, completion_tokens=last.generation_tokens)


class ServerLLM:
    """Any OpenAI-compatible server, e.g. `vllm serve Qwen/Qwen3.8-27B-FP8` on a GPU box.
    Thread-safe, so criteria and students can be graded in parallel."""

    def __init__(self, base_url, model_id, max_tokens=4096):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model_id = model_id
        self.max_tokens = max_tokens

    def chat(self, system, user, think=True):
        import urllib.request

        body = dict(model=self.model_id, max_tokens=self.max_tokens, temperature=0.6, top_p=0.95,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    chat_template_kwargs={"enable_thinking": think})
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as resp:
            data = json.load(resp)
        usage = data.get("usage", {})
        return data["choices"][0]["message"]["content"] or "", dict(
            prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))


class DryRunLLM:
    """Writes every prompt to a folder instead of calling a model (for checking prompts and sizes)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def chat(self, system, user, think=True, name="prompt"):
        (self.folder / f"{name}.txt").write_text(f"=== SYSTEM ===\n{system}\n\n=== USER ===\n{user}")
        return '{"score": 0, "deductions": [], "rationale": "dry run"}', dict(prompt_tokens=0, completion_tokens=0)



def last_json_object(raw, required_key):
    """The last JSON object in the reply (after any <think> block) that has `required_key`.
    Replies may quote student code full of braces, so scan from the end."""
    answer = raw.split("</think>")[-1]
    decoder = json.JSONDecoder()
    for start in reversed([m.start() for m in re.finditer(r"\{", answer)]):
        try:
            v, _ = decoder.raw_decode(answer[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(v, dict) and required_key in v:
            return v
    raise ValueError(f"no JSON object with '{required_key}' in reply")
