"""Shared helpers: model loading, layer access, JSONL IO."""
import json
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _load_dotenv():
    """Read KEY=VALUE lines from the repo-root .env (gitignored) into os.environ, e.g. HF_TOKEN."""
    env = Path(__file__).resolve().parent.parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def load(model_name, dtype=torch.bfloat16, device="cuda", attn_impl=None):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    kw = {"torch_dtype": dtype, "device_map": device}
    if attn_impl:
        kw["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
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


def chat_messages(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
