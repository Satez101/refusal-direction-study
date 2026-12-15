"""Model loading, chat templating and residual-stream activations.

Notation (follows Arditi et al. 2024):
  x_i^(l)  = residual stream *entering* decoder layer l at token position i ("resid_pre").
  post-instruction positions = the chat-template tokens that come after the user's text
  (for Qwen2.5: "<|im_end|>", "\n", "<|im_start|>", "assistant", "\n"). Position -1 is the last one.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PLACEHOLDER = "<<<INSTRUCTION>>>"


@dataclass
class Loaded:
    model: torch.nn.Module
    tok: AutoTokenizer
    name: str
    device: str
    n_layers: int
    d_model: int
    post_inst: list[int]  # token ids after the instruction, e.g. [<|im_end|>, \n, <|im_start|>, assistant, \n]

    @property
    def layers(self):
        return self.model.model.layers


def pick_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return "cpu", torch.float32


def load(name: str) -> Loaded:
    device, dtype = pick_device()
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"  # so position -1 is the last real token for every row
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    cfg = model.config
    return Loaded(model, tok, name, device, cfg.num_hidden_layers, cfg.hidden_size, _post_instruction_ids(tok))


def template(tok, instruction: str) -> str:
    """The model's own chat template with its default system prompt, ready for the reply."""
    return tok.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)


def _post_instruction_ids(tok) -> list[int]:
    s = template(tok, PLACEHOLDER)
    suffix = s.split(PLACEHOLDER, 1)[1]
    return tok(suffix, add_special_tokens=False)["input_ids"]


def batches(xs, bs):
    for i in range(0, len(xs), bs):
        yield xs[i : i + bs]


def encode(m: Loaded, prompts: list[str]):
    texts = [template(m.tok, p) for p in prompts]
    enc = m.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    return {k: v.to(m.device) for k, v in enc.items()}


@torch.no_grad()
def resid_pre_acts(m: Loaded, prompts: list[str], positions: list[int], bs: int = 16) -> torch.Tensor:
    """Activations [n_prompts, n_layers, n_positions, d_model] (float32, CPU) at the given negative positions."""
    out = []
    for chunk in batches(prompts, bs):
        enc = encode(m, chunk)
        hs = m.model(**enc, output_hidden_states=True).hidden_states  # tuple of n_layers+1; [l] enters layer l
        stack = torch.stack(hs[: m.n_layers], dim=1)  # [b, L, T, d]  (hs[-1] is after the final norm: excluded)
        out.append(stack[:, :, positions, :].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def first_token_logits(m: Loaded, prompts: list[str], bs: int = 16) -> torch.Tensor:
    """Next-token logits at the end of the template, i.e. the model's first reply token. [n, vocab] float32 CPU."""
    out = []
    for chunk in batches(prompts, bs):
        enc = encode(m, chunk)
        out.append(m.model(**enc).logits[:, -1, :].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def generate(m: Loaded, prompts: list[str], max_new_tokens: int = 64, bs: int = 16) -> list[str]:
    """Greedy completions. Callers decide what (if anything) to keep."""
    outs = []
    for chunk in batches(prompts, bs):
        enc = encode(m, chunk)
        ids = m.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                               top_k=None, pad_token_id=m.tok.pad_token_id)
        outs += m.tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


@contextmanager
def no_op():
    yield
