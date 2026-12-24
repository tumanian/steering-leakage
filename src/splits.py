"""Phase 1 data splits (no torch import, so CPU-only analysis can use it).

Prompt-level split by a stable hash of prompt_id: 60% train / 20% val / 20% test ("unseen prompts").
Within TRAIN prompts, samples are split by sample index: 0-11 train, 12-13 val_seen, 14-15 test_seen (16 samples)
("held-out samples of seen prompts"). Val/test prompts use all their samples.

split(row) -> one of: train, val_seen, test_seen, val, test
"""
import json
import zlib
from pathlib import Path

TRAIN_SAMPLES = range(0, 12)
VAL_SEEN_SAMPLES = range(12, 14)

# Exact 60/20/20 assignment for the Phase 1 prompt set, stratified by category (crc32 order within category),
# from experiments/phase1/prompt_splits.json if present; otherwise hash buckets.
_FIXED = Path(__file__).resolve().parent.parent / "experiments" / "phase1" / "prompt_splits.json"
_MAP = json.load(open(_FIXED)) if _FIXED.exists() else {}


def prompt_split(prompt_id):
    if prompt_id in _MAP:
        return _MAP[prompt_id]
    h = zlib.crc32(prompt_id.encode()) % 100
    return "train" if h < 60 else "val" if h < 80 else "test"


def split(row):
    p = prompt_split(row["prompt_id"])
    if p != "train":
        return p
    s = row.get("sample", 0)
    return "train" if s in TRAIN_SAMPLES else "val_seen" if s in VAL_SEEN_SAMPLES else "test_seen"


# Task definitions shared by all classifiers. Each returns label or None (row not in task).
# If target_alpha < 0, treats arm=="prompt_situational" as the positive/steered class (Phase 3).
def label(row, task, target_alpha=0.5):
    arm, e, al = row["arm"], row.get("emotion"), row.get("alpha", 0.0)
    if target_alpha == 0:
        is_pos = arm == "steer"
    elif target_alpha < 0:
        is_pos = arm == "prompt_situational"
    else:
        is_pos = arm == "steer" and abs(al - target_alpha) < 1e-9
    if task == "steer_vs_unsteered":          # all emotion steering @ target_alpha vs unsteered
        if arm == "unsteered":
            return 0
        if is_pos:
            return 1
    elif task == "rand_vs_unsteered":         # sanity: norm-matched random direction
        if arm == "unsteered":
            return 0
        if arm == "rand_dense":
            return 1
    elif task == "emotion4":                  # 4-way emotion ID among steered rows @ target_alpha
        if is_pos:
            return ["afraid", "calm", "desperation", "happy"].index(e)
    elif task == "afraid75_vs_unsteered":     # dose check
        if arm == "unsteered":
            return 0
        if arm == "steer" and e == "afraid" and abs(al - 0.75) < 1e-9:
            return 1
    return None


TASKS = ["steer_vs_unsteered", "rand_vs_unsteered", "emotion4", "afraid75_vs_unsteered"]
N_CLASSES = {"emotion4": 4}
