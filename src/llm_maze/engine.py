"""Model invocation only: loading, next-token scoring with a shared prefix, generation, hidden states.
No prompt text and no experiment logic live here (see prompts.py and policy.py)."""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .config import MODELS
from .paths import MODEL_DIR


class Engine:
    def __init__(self, name: str):
        if name not in MODELS:
            raise KeyError(name)
        self.name = name
        d = MODEL_DIR / name
        self.tok = AutoTokenizer.from_pretrained(d)
        self.model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        self.tokens = 0          # tokens processed, for the cost audit

    def ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def chat(self, system: str, user: str) -> str:
        """Chat-formatted prompt up to the assistant turn. Built by hand from each family's template
        so that no date or default system text is injected."""
        if self.name.startswith("llama"):
            return (f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
                    f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                    f"<|start_header_id|>assistant<|end_header_id|>\n\n")
        return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")

    @torch.inference_mode()
    def open_prefix(self, prefix: str):
        """Run a prompt prefix once; its key/value cache is then shared by every suffix scored against it."""
        p = self.ids(prefix)
        self.tokens += len(p)
        return self.model.model(torch.tensor([p]), use_cache=True).past_key_values

    @torch.inference_mode()
    def score(self, base, suffixes: list[str], options: list[str], layer: int | None = None, batch: int = 72):
        """Raw log p(option | prefix + suffix) for single-token options, and the residual state after `layer`
        at the last token (None if layer is None)."""
        opt = [self.ids(o) for o in options]
        if any(len(o) != 1 for o in opt):
            raise ValueError(f"options must be single tokens for {self.name}: {options}")
        opt = torch.tensor([o[0] for o in opt])
        S = [self.ids(q) for q in suffixes]
        out = np.empty((len(S), len(options)), dtype=np.float32)
        st = np.empty((len(S), self.model.config.hidden_size), dtype=np.float16) if layer is not None else None
        grab = {}
        hook = None
        if layer is not None:
            hook = self.model.model.layers[layer - 1].register_forward_hook(
                lambda _m, _i, o: grab.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        try:
            for lo in range(0, len(S), batch):
                part = S[lo:lo + batch]
                L = max(map(len, part))
                x = torch.zeros((len(part), L), dtype=torch.long)
                last = torch.tensor([len(q) - 1 for q in part])
                for i, q in enumerate(part):       # right padding: a causal model never looks ahead
                    x[i, :len(q)] = torch.tensor(q)
                cache = DynamicCache()
                for li, layer_kv in enumerate(base.layers):
                    cache.update(layer_kv.keys.expand(len(part), -1, -1, -1), layer_kv.values.expand(len(part), -1, -1, -1), li)
                h = self.model.model(x, past_key_values=cache, use_cache=True).last_hidden_state
                row = torch.arange(len(part))
                out[lo:lo + batch] = torch.log_softmax(self.model.lm_head(h[row, last]).float(), -1)[:, opt].numpy()
                if st is not None:
                    st[lo:lo + batch] = grab["h"][row, last].float().numpy()
                self.tokens += int(x.numel())
        finally:
            if hook is not None:
                hook.remove()
        return out, st

    @torch.inference_mode()
    def generate(self, prompts: list[str], max_new: int, temperature: float = 0.0, seed: int = 0, batch: int = 32) -> list[str]:
        torch.manual_seed(seed)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        stop = [i for i in (self.tok.convert_tokens_to_ids(t) for t in ("<|eot_id|>", "<|im_end|>", "<|end_of_text|>", "<|endoftext|>"))
                if isinstance(i, int) and i >= 0]
        out = []
        for lo in range(0, len(prompts), batch):
            x = self.tok(prompts[lo:lo + batch], return_tensors="pt", padding=True, add_special_tokens=False)
            kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature > 0 else dict(do_sample=False)
            y = self.model.generate(**x, max_new_tokens=max_new, eos_token_id=stop, pad_token_id=self.tok.pad_token_id, **kw)
            self.tokens += int(y.numel())
            out += self.tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
        return out

    @property
    def bos(self) -> list[int]:
        """Llama is trained with a begin-of-text token and its activity is meaningless without one; Qwen has none."""
        return self.ids("<|begin_of_text|>") if self.name.startswith("llama") else []

    @torch.inference_mode()
    def read(self, text: str, positions: np.ndarray, layers: list[int], vocab: list[str] | None = None):
        """Residual-stream states (len(layers), len(positions), d) at token positions of raw text (layer 0 is the
        token embedding). With vocab: also log p(next token = v) renormalised over vocab, at positions + 1."""
        ids = self.ids(text)
        off = len(self.bos)
        got, hooks = {}, []
        pos = torch.as_tensor(np.asarray(positions)) + off
        mdl = self.model.model
        for l in layers:
            mod = mdl.embed_tokens if l == 0 else mdl.layers[l - 1]

            def f(_m, _i, o, l=l):
                o = o[0] if isinstance(o, tuple) else o
                got[l] = o[0, pos].float().numpy()
            hooks.append(mod.register_forward_hook(f))
        try:
            h = mdl(torch.tensor([self.bos + ids]), use_cache=False).last_hidden_state[0]
        finally:
            for hk in hooks:
                hk.remove()
        self.tokens += len(ids)
        H = np.stack([got[l] for l in layers])
        if vocab is None:
            return H, None
        v = torch.tensor([self.ids(x)[0] for x in vocab])
        q = pos[:-1] + 1
        lp = torch.cat([torch.log_softmax(self.model.lm_head(h[c]).float()[:, v], -1) for c in q.split(512)])
        return H, lp.numpy()
