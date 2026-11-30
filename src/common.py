"""Shared helpers: model loading, layer access, JSONL IO."""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(model_name, dtype=torch.bfloat16, device="cuda"):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map=device)
    model.eval()
    return model, tok


def decoder_layers(model):
    """Return the list of transformer blocks (Llama / Qwen2 / Gemma2 all use model.model.layers)."""
    return model.model.layers


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def chat(tok, user, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
