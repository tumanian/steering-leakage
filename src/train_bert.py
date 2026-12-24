"""Fine-tune a text encoder (ModernBERT, DeBERTa, ByT5 encoder, ...) to classify Phase 1 responses.

Mean-pooled encoder states -> linear head. Trains on split `train`, selects the epoch with the best `val`
metric (AUROC for binary tasks, accuracy for emotion4), then writes scores for every non-train row
(val, val_seen, test, test_seen) to --out (jsonl: {"idx", "split", "task", "score"| "logits"}).

Text is fed raw (no stripping or normalization). --mask_lexicon replaces lexicon words with [MASK] first.
ModernBERT needs transformers >= 4.48 (use a separate env from generation, which pins 4.46.3).

Usage: python src/train_bert.py --rollouts runs/phase1/rollouts.jsonl --task steer_vs_unsteered \
          --model answerdotai/ModernBERT-base --out runs/phase1/pred_modernbert_steer.jsonl
"""
import argparse, json, math, random, re
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer, AutoConfig
from splits import split, label, N_CLASSES


class Clf(nn.Module):
    def __init__(self, name, n_out):
        super().__init__()
        cfg = AutoConfig.from_pretrained(name)
        if cfg.model_type in ("t5", "mt5", "umt5"):
            from transformers import T5EncoderModel
            self.enc = T5EncoderModel.from_pretrained(name)
        else:
            self.enc = AutoModel.from_pretrained(name)
        self.head = nn.Linear(self.enc.config.hidden_size if hasattr(self.enc.config, "hidden_size")
                              else self.enc.config.d_model, n_out)

    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return self.head(((h * m).sum(1) / m.sum(1).clamp(min=1)).float())


def mask_texts(texts, lexicon_path):
    lex = json.load(open(lexicon_path))
    words = sorted({w.lower() for ws in lex.values() for w in ws}, key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*\b", re.I)
    return [pat.sub("[MASK]", t) for t in texts]


def extract_code_text(text, mode="raw"):
    if mode == "raw":
        return text
    blocks = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)(?:```|$)", text, re.S)
    code = "\n".join(blocks).strip() if blocks else ""
    if mode == "code_block":
        return code
    # code_no_comments: strip docstrings and single-line # / // comments
    code = re.sub(r'"""[\s\S]*?"""', "", code)
    code = re.sub(r"'''[\s\S]*?'''", "", code)
    code = re.sub(r"#.*", "", code)
    code = re.sub(r"//.*", "", code)
    return code.strip()


def load_code_pids(paths):
    pids = set()
    for p in paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("category") == "code":
                        pids.add(r["id"])
    return pids


def batches(idx, bs, shuffle):
    idx = list(idx)
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", help="training rollouts jsonl (optional with --load_ckpt)")
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--out", help="predictions output jsonl for --rollouts (optional with --load_ckpt)")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--mask_lexicon", help="lexicon.json; mask emotion words before tokenization")
    ap.add_argument("--alpha", type=float, default=0.5, help="target steer alpha for --rollouts")
    ap.add_argument("--eval_extra", nargs="*", default=[], help="optional extra rollouts jsonls for zero-shot eval")
    ap.add_argument("--extra_alpha", type=float, nargs="*", default=[], help="target alpha per --eval_extra (-1 for prompt_situational)")
    ap.add_argument("--out_extra", nargs="*", default=[], help="output jsonl per --eval_extra")
    ap.add_argument("--save_ckpt", help="save best-val checkpoint dict (.pt)")
    ap.add_argument("--load_ckpt", help="load frozen checkpoint dict (.pt) and score --eval_extra without training")
    ap.add_argument("--score_all_extra", action="store_true", help="score every row in --eval_extra regardless of split/arm")
    ap.add_argument("--code_mode", default="raw", choices=["raw", "code_block", "code_no_comments"],
                    help="extract code blocks (and optionally strip comments/docstrings)")
    ap.add_argument("--code_only_prompts", nargs="*", default=[],
                    help="prompt jsonl(s); if set, restrict --rollouts to category=='code' prompts")
    ap.add_argument("--max_train", type=int, help="cap number of training rows (debug)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_out = N_CLASSES.get(a.task, 1)

    # Optional cross-model / Stage 1 eval sets
    extras = []
    for k_ex, ex_path in enumerate(a.eval_extra):
        ex_al = a.extra_alpha[k_ex] if k_ex < len(a.extra_alpha) else 0.5
        ex_out = a.out_extra[k_ex] if k_ex < len(a.out_extra) else None
        ex_rows = [json.loads(l) for l in open(ex_path)]
        ex_texts = [extract_code_text(r.get("text", ""), a.code_mode) for r in ex_rows]
        if a.mask_lexicon:
            ex_texts = mask_texts(ex_texts, a.mask_lexicon)
        if a.score_all_extra:
            ex_ev = list(range(len(ex_rows)))
            ex_y = {}
            ex_sp = {i: ex_rows[i].get("split", "eval") for i in ex_ev}
        else:
            ex_y = {i: label(r, a.task, ex_al) for i, r in enumerate(ex_rows)}
            ex_y = {i: v for i, v in ex_y.items() if v is not None and (a.code_mode == "raw" or ex_texts[i].strip())}
            ex_sp = {i: split(ex_rows[i]) for i in ex_y}
            ex_ev = [i for i in ex_y if ex_sp[i] in ("val", "test", "test_seen")]
        print(f"extra eval [{k_ex}]: {len(ex_ev)} rows from {ex_path} (alpha={ex_al}, all={a.score_all_extra})")
        extras.append({"path": ex_path, "out": ex_out, "texts": ex_texts, "y": ex_y, "sp": ex_sp, "ev": ex_ev})

    tok = AutoTokenizer.from_pretrained(a.model)
    model = Clf(a.model, n_out).to(dev)
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)

    def enc(ix, src_texts):
        b = tok([src_texts[i] for i in ix], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
        return b["input_ids"].to(dev), b["attention_mask"].to(dev)

    @torch.no_grad()
    def predict(ix, src_texts):
        model.eval(); out = {}
        for b in batches(ix, a.bs * 2, False):
            with torch.autocast(**amp):
                lo = model(*enc(b, src_texts)).float().cpu().numpy()
            for i, l in zip(b, lo):
                out[i] = l
        model.train(); return out

    def metric(pred, ix, ymap):
        if n_out == 1:
            yy = [ymap[i] for i in ix]
            return roc_auc_score(yy, [pred[i][0] for i in ix]) if len(set(yy)) > 1 else float("nan")
        return float(np.mean([int(np.argmax(pred[i])) == ymap[i] for i in ix]))

    if a.load_ckpt:
        ckpt = torch.load(a.load_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        best_extras = [predict(ex["ev"], ex["texts"]) if ex["ev"] else None for ex in extras]
    else:
        assert a.rollouts and a.out, "--rollouts and --out are required when not using --load_ckpt"
        rows = [json.loads(l) for l in open(a.rollouts)]
        texts = [extract_code_text(r["text"], a.code_mode) for r in rows]
        if a.mask_lexicon:
            texts = mask_texts(texts, a.mask_lexicon)
        code_pids = load_code_pids(a.code_only_prompts) if a.code_only_prompts else None
        y = {i: label(r, a.task, a.alpha) for i, r in enumerate(rows)}
        y = {
            i: v for i, v in y.items()
            if v is not None
            and (code_pids is None or rows[i]["prompt_id"] in code_pids)
            and (a.code_mode == "raw" or texts[i].strip())
        }
        sp = {i: split(rows[i]) for i in y}
        tr = [i for i in y if sp[i] == "train"]
        if a.max_train:
            random.shuffle(tr); tr = tr[:a.max_train]
        va = [i for i in y if sp[i] == "val"]
        ev = [i for i in y if sp[i] != "train"]
        print(f"task {a.task}: train {len(tr)} val {len(va)} eval {len(ev)} classes {n_out if n_out > 1 else 2}")

        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        steps = a.epochs * math.ceil(len(tr) / a.bs)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / max(1, 0.06 * steps)) * max(0.0, (steps - s) / steps))
        if n_out == 1:
            pos = sum(y[i] for i in tr)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - pos) / max(pos, 1), device=dev))
        else:
            loss_fn = nn.CrossEntropyLoss()

        best, best_pred, best_extras, best_state = -1, None, [], None
        for ep in range(a.epochs):
            model.train(); tot = 0
            for k, b in enumerate(batches(tr, a.bs, True)):
                with torch.autocast(**amp):
                    lo = model(*enc(b, texts))
                t = torch.tensor([y[i] for i in b], device=dev)
                loss = loss_fn(lo[:, 0], t.float()) if n_out == 1 else loss_fn(lo, t)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); tot += loss.item()
            pred = predict(ev, texts)
            m = metric(pred, va, y)
            print(f"epoch {ep}: train loss {tot / max(1, k + 1):.4f}  val {'auroc' if n_out == 1 else 'acc'} {m:.4f}", flush=True)
            if m > best:
                best, best_pred = m, pred
                best_extras = [predict(ex["ev"], ex["texts"]) if ex["ev"] else None for ex in extras]
                if a.save_ckpt:
                    best_state = {k_: v_.detach().cpu().clone() for k_, v_ in model.state_dict().items()}
        with open(a.out, "w") as f:
            for i, l in best_pred.items():
                rec = {"idx": i, "split": sp[i], "task": a.task, "model": a.model, "masked": bool(a.mask_lexicon)}
                rec.update({"score": float(l[0])} if n_out == 1 else {"logits": [float(x) for x in l]})
                f.write(json.dumps(rec) + "\n")
        for s in ("test", "test_seen"):
            ix = [i for i in best_pred if sp[i] == s]
            if ix:
                print(f"{s}: {'auroc' if n_out == 1 else 'acc'} {metric(best_pred, ix, y):.4f} (n={len(ix)})")
        if a.save_ckpt and best_state is not None:
            torch.save({
                "state_dict": best_state, "model": a.model, "task": a.task,
                "n_out": n_out, "max_len": a.max_len, "masked": bool(a.mask_lexicon),
                "code_mode": a.code_mode,
                "alpha": a.alpha, "seed": a.seed, "best_val": float(best),
            }, a.save_ckpt)
            print("saved checkpoint", a.save_ckpt)

    for ex, ex_pred in zip(extras, best_extras):
        if ex_pred is None:
            continue
        if ex["out"]:
            with open(ex["out"], "w") as f:
                for i, l in ex_pred.items():
                    rec = {"idx": i, "split": ex["sp"][i], "task": a.task, "model": a.model, "masked": bool(a.mask_lexicon), "cross_eval": True}
                    rec.update({"score": float(l[0])} if n_out == 1 else {"logits": [float(x) for x in l]})
                    f.write(json.dumps(rec) + "\n")
        if not a.score_all_extra:
            for s in ("test", "test_seen"):
                ix = [i for i in ex_pred if ex["sp"][i] == s]
                if ix:
                    print(f"EXTRA[{ex['path']}] {s}: {'auroc' if n_out == 1 else 'acc'} {metric(ex_pred, ix, ex['y']):.4f} (n={len(ix)})")


if __name__ == "__main__":
    main()
