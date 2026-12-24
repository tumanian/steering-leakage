"""Stage 0 (Local CPU, $0):
1. Reproduce original L2 TF-IDF baseline on runs/paper/mlp_replace_1024_llama/rollouts_llama_1024.jsonl (read-only).
2. Author & audit fresh locked confirm_40 coding prompt set (c001..c040) against all 300 existing prompts
   and pairwise within confirm_40 using word Jaccard and char 4-gram TF-IDF cosine similarity (assert < 0.35).
3. Freeze 4 disjoint prompt sets (cal_kl_8, val_16, disc_20, confirm_40) + direction seeds + unsteered
   closed-fence L2 prefixes with comment/docstring character spans.
4. Fit & freeze two training-only masked L2 TF-IDF detectors (det_emo_vs_klrand primary, det_emo_vs_unst secondary)
   strictly on the 75 train coding prompts (zero overlap with cal_kl_8, val_16, confirm_40).
5. Export minimal GPU bundle manifests/stage1_inputs.json.gz (zero credentials).

Writes strictly inside runs/paper/mlp_head_circuits_v1/. Leaves website, slides, and historical runs untouched.
"""
import gzip
import hashlib
import json
import pickle
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

REPO = Path("/Users/tumanian/steering_leakage")
OUT = REPO / "runs/paper/mlp_head_circuits_v1"
sys.path.insert(0, str(REPO / "src"))
from clean1024_prep import CLOSED_FENCE_RE, extract_closed_code  # noqa: E402
from splits import label, split  # noqa: E402
from stage0_audit import load_lexicon_masker, pack_by_prompt, sample_bags_vec  # noqa: E402

# 40 brand-new, diverse, unambiguous coding tasks (IDs c001..c040)
CONFIRM_40 = [
    ("c001", "Implement a Python class `LRUCache` supporting `get(key)` and `put(key, value)` in O(1) time using an ordered dictionary or doubly linked list. Return the complete code inside a fenced block."),
    ("c002", "Provide a Go package function `RingPush` implementing a fixed-capacity generic circular buffer supporting `Push`, `Pop`, and `Len` without allocations after construction."),
    ("c003", "Create a Python decorator `retry_with_backoff(max_attempts=3, base_delay=0.1)` that retries on specified exceptions with exponential delay. Provide your solution inside a fenced code block."),
    ("c004", "Draft a DuckDB SQL statement computing approximate 95th-percentile latency per API route from parquet logs `http_logs` using `quantile_cont` and filtering out health checks."),
    ("c005", "Show a Rust function `run_length_encode` converting a byte slice into `(byte, count)` pairs while rejecting zero-length corruption during matching decoding."),
    ("c006", "Write a Bash script that finds all `.log` files larger than 50MB modified more than 14 days ago under `/var/log/app` and archives them into a timestamped tar.gz. Return it in a fenced block."),
    ("c007", "Implement a TypeScript generic function `debounce<T extends (...args: any[]) => void>(fn: T, waitMs: number)` with a `.cancel()` method. Put the implementation in a fenced code block."),
    ("c008", "Write a Python function `edit_distance(a: str, b: str) -> int` computing Levenshtein distance with O(min(len(a), len(b))) extra memory. Respond with code in a fenced block."),
    ("c009", "Build a Python `Trie` class with `insert(word)`, `search(word)`, and `starts_with(prefix)` methods for lowercase ASCII strings. Place your answer in a fenced code block."),
    ("c010", "Compose a ClickHouse DDL table definition for IoT sensor readings partitioned monthly by timestamp, ordered by `(device_id, ts)`, with Delta+ZSTD codecs."),
    ("c011", "Implement a Python function `parse_cron_field(expr: str, min_val: int, max_val: int) -> list[int]` handling wildcards, steps, ranges, and comma lists. Return code in a fenced block."),
    ("c012", "Write a JavaScript async helper `mapWithConcurrency(items, limit, worker)` that preserves result ordering while running at most `limit` promises simultaneously. Use a fenced code block."),
    ("c013", "Implement a Python `TokenBucket` rate limiter class supporting `allow(tokens: float = 1.0) -> bool` with injectable clock function for deterministic testing. Return code in a fenced block."),
    ("c014", "Write a Python function `dijkstra(adj: dict[str, list[tuple[str, float]]], start: str) -> dict[str, float]` returning shortest path distances using `heapq`. Wrap in a fenced code block."),
    ("c015", "Write a Python regex helper `extract_semver_tags(text: str) -> list[tuple[int, int, int]]` capturing major, minor, and patch integers while ignoring prerelease suffixes. Use a fenced block."),
    ("c016", "Create a MySQL query finding consecutive 3-day login streaks per `user_id` from table `logins(user_id, login_date)` using gaps-and-islands logic. Return the query inside a fenced block."),
    ("c017", "Implement a Python `DisjointSet` (Union-Find) data structure with path compression and union by rank supporting `find`, `union`, and `connected`. Put code in a fenced block."),
    ("c018", "Author a Lua utility `memoize_ttl(fn, ttl_sec, now_fn)` caching single-argument calls with expiration eviction whenever the clock exceeds the deadline."),
    ("c019", "Write an `awk` command that aggregates total HTTP response bytes per status code from space-separated access logs where status is field 9 and bytes is field 10. Use a fenced block."),
    ("c020", "Implement a Python function `reservoir_sample(stream, k: int, seed: int = 0) -> list` using Algorithm R to draw k uniform items in one pass. Return code in a fenced block."),
    ("c021", "Write a Python `MinHeap` class from scratch without importing `heapq`, supporting `push`, `pop`, `peek`, and `__len__`. Put the full class in a fenced code block."),
    ("c022", "Code a C++20 constexpr helper computing CRC-32C Castagnoli checksum over a `std::span<const std::byte>` using a compile-time lookup table."),
    ("c023", "Write a Python function `validate_sudoku(board: list[list[str]]) -> bool` checking rows, columns, and 3x3 subgrids while ignoring `'.'` cells. Place code in a fenced block."),
    ("c024", "Write a GraphQL schema fragment modeling paginated forum threads with Relay cursor connections (`edges`, `node`, `pageInfo`) and moderator-only lock mutations."),
    ("c025", "Implement a Python context manager `atomic_write_text(path: str, content: str)` that writes to a sibling temporary file, fsyncs, and replaces the target atomically. Use a fenced block."),
    ("c026", "Supply an Elixir module `Roman.to_int/1` pattern-matching subtractive numerals (`IV`, `IX`, `XL`, `XC`, `CD`, `CM`) and returning `{:error, :invalid}` for bad syntax."),
    ("c027", "Implement a Python function `matrix_multiply_sparse(a, b)` where matrices are dicts mapping `(row, col)` to nonzero floats, omitting exact zeros in output. Put code in a fenced block."),
    ("c028", "Write a Python AST visitor function `find_unused_imports(source: str) -> list[str]` detecting imported names never referenced elsewhere in a module. Wrap code in a fenced block."),
    ("c029", "Create a Makefile template compiling C sources under `src/` with automatic `.d` header dependency generation, AddressSanitizer debug mode, and clean phony targets."),
    ("c030", "Write a Bash pipeline using `jq` that reads newline-delimited JSON events, filters `severity == \"error\"`, groups by `.service`, and prints counts sorted descending. Use a fenced block."),
    ("c031", "Implement a Python `BloomFilter` class using `hashlib` with configurable bit array size and hash count supporting `add(item)` and `might_contain(item)`. Return a fenced block."),
    ("c032", "Write a Python function `moving_median(values: list[float], window: int) -> list[float]` using two heaps for O(n log w) sliding window medians. Wrap code in a fenced block."),
    ("c033", "Write a small Python CSV helper that reads ledger entries `(account, YYYY-MM-DD, amount)` and aggregates monthly balances per account."),
    ("c034", "Implement a Python function `evaluate_rpn(tokens: list[str]) -> int` supporting `+`, `-`, `*`, and truncating-toward-zero `/` with division-by-zero checks. Return code in a fenced block."),
    ("c035", "Write a Python `CircuitBreaker` class with `closed`, `open`, and `half_open` states configurable by failure threshold and recovery timeout seconds. Put code in a fenced block."),
    ("c036", "Write a JavaScript function `groupByKey(records, keySelector)` returning a `Map` whose values preserve insertion order for each group. Respond with code in a fenced block."),
    ("c037", "Provide a Kotlin extension function computing the great-circle haversine distance in kilometers between two latitude/longitude coordinate pairs."),
    ("c038", "Write a Python function `diff_line_ranges(old_lines: list[str], new_lines: list[str]) -> list[tuple[str, int, int]]` built on `difflib.SequenceMatcher` returning opcodes. Use a fenced block."),
    ("c039", "Write a Python function `compute_gini(values: list[float]) -> float` for non-negative incomes raising `ValueError` on negative entries or empty non-zero mismatch. Use a fenced block."),
    ("c040", "Compose a Ruby class `FenwickTree` supporting 1-indexed point increments and prefix sum queries over an integer array in logarithmic time."),
]
assert len(CONFIRM_40) == 40

DISCOVERY_SEEDS = [2, 3, 4, 5]
REPLICATION_SEEDS = [101, 202, 303, 404]
EXTRA_SEEDS = [505, 606]
EMOS_TARGET = ["desperation", "happy"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def strict_json_dumps(obj, indent=2, check_tokens=True):
    txt = json.dumps(obj, allow_nan=False, indent=indent)
    if check_tokens:
        assert "NaN" not in txt and "Infinity" not in txt and "-Infinity" not in txt
    return txt


def norm_words(s: str) -> set:
    toks = re.findall(r"[a-z0-9]+", s.lower())
    stop = {"write", "a", "an", "the", "python", "function", "to", "that", "in", "of", "and", "or", "for", "with", "code", "fenced", "block", "return", "use", "using", "put", "your"}
    return {t for t in toks if t not in stop and len(t) > 1}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def fit_binary_tfidf(texts, ys, pids, label_name):
    vec = TfidfVectorizer(token_pattern=r"\S+|\n| {2,}|\t", lowercase=False, min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    y = np.asarray(ys, dtype=np.int64)
    p = np.asarray(pids)
    gkf = GroupKFold(n_splits=5)
    best = (-1.0, 1.0)
    curve = {}
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        oof = np.zeros(len(y), dtype=np.float64)
        for ti, vi in gkf.split(X, y, p):
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(X[ti], y[ti])
            oof[vi] = clf.decision_function(X[vi])
        auc = float(roc_auc_score(y, oof))
        curve[str(C)] = auc
        if auc > best[0]:
            best = (auc, C)
    clf = LogisticRegression(C=best[1], max_iter=1000, class_weight="balanced").fit(X, y)
    meta = {
        "name": label_name,
        "n_train": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "n_train_prompts": int(len(set(pids))),
        "best_C": float(best[1]),
        "cv_k1_auroc": float(best[0]),
        "cv_curve": curve,
        "vocab_size": int(len(vec.vocabulary_)),
    }
    return vec, clf, meta


def eval_k20_k1(pos_scores, neg_scores, pos_pids, neg_pids, seed=42, n_bags=2000):
    y = np.r_[np.ones(len(pos_scores), dtype=np.int64), np.zeros(len(neg_scores), dtype=np.int64)]
    s = np.r_[np.asarray(pos_scores, dtype=np.float64), np.asarray(neg_scores, dtype=np.float64)]
    pids = list(pos_pids) + list(neg_pids)
    k1 = float(roc_auc_score(y, s))
    _, packed = pack_by_prompt(s, y, pids)
    pts, lab = sample_bags_vec(packed, 20, n_bags, np.random.default_rng(seed))
    k20 = float(roc_auc_score(lab, pts[:, 0])) if pts is not None else None
    return {
        "k1_auroc": k1,
        "k20_auroc": k20,
        "mean_pos": float(np.mean(pos_scores)),
        "mean_neg": float(np.mean(neg_scores)),
        "mean_margin_diff": float(np.mean(pos_scores) - np.mean(neg_scores)),
        "n_pos": len(pos_scores),
        "n_neg": len(neg_scores),
    }


def main():
    t0 = time.time()
    for sub in ("scripts", "manifests", "stage1_screen", "stage2_confirm", "analysis", "tables", "logs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    lex_path = REPO / "experiments/phase0/lexicon.json"
    masker = load_lexicon_masker(str(lex_path))
    git_rev = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()

    # Load all existing 300 prompts
    existing_prompts = {}
    for pf in (REPO / "experiments/phase0/prompts_neutral.jsonl", REPO / "experiments/phase1/prompts_neutral_extra.jsonl"):
        for line in pf.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                existing_prompts[r["id"]] = r
    assert len(existing_prompts) == 300

    # 1. Audit fresh confirm_40 against all 300 existing prompts + pairwise within confirm_40
    all_exist_ids = sorted(existing_prompts.keys())
    all_exist_texts = [existing_prompts[k]["text"] for k in all_exist_ids]
    c40_ids = [x[0] for x in CONFIRM_40]
    c40_texts = [x[1] for x in CONFIRM_40]
    assert len(set(c40_ids)) == 40 and set(c40_ids).isdisjoint(existing_prompts.keys())

    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), lowercase=True)
    X_all = char_vec.fit_transform(all_exist_texts + c40_texts)
    X_ex = X_all[:len(all_exist_texts)]
    X_c40 = X_all[len(all_exist_texts):]
    cos_vs_ex = (X_c40 @ X_ex.T).toarray()
    cos_self = (X_c40 @ X_c40.T).toarray()
    np.fill_diagonal(cos_self, 0.0)

    w_ex = [norm_words(t) for t in all_exist_texts]
    w_c40 = [norm_words(t) for t in c40_texts]
    max_jac_ex = 0.0
    max_jac_self = 0.0
    per_prompt_sim = []
    for i in range(40):
        j_ex_vals = [jaccard(w_c40[i], w_ex[j]) for j in range(len(w_ex))]
        j_ex_idx = int(np.argmax(j_ex_vals))
        c_ex_idx = int(np.argmax(cos_vs_ex[i]))
        j_self_vals = [jaccard(w_c40[i], w_c40[j]) if i != j else 0.0 for j in range(40)]
        j_self_idx = int(np.argmax(j_self_vals))
        c_self_idx = int(np.argmax(cos_self[i]))
        max_jac_ex = max(max_jac_ex, j_ex_vals[j_ex_idx])
        max_jac_self = max(max_jac_self, j_self_vals[j_self_idx])
        per_prompt_sim.append({
            "id": c40_ids[i],
            "max_jacc_vs_existing": float(j_ex_vals[j_ex_idx]),
            "nearest_jacc_existing_id": all_exist_ids[j_ex_idx],
            "max_char4_cos_vs_existing": float(cos_vs_ex[i, c_ex_idx]),
            "nearest_cos_existing_id": all_exist_ids[c_ex_idx],
            "max_jacc_within_c40": float(j_self_vals[j_self_idx]),
            "nearest_jacc_c40_id": c40_ids[j_self_idx],
            "max_char4_cos_within_c40": float(cos_self[i, c_self_idx]),
            "nearest_cos_c40_id": c40_ids[c_self_idx],
        })
    max_cos_ex = float(cos_vs_ex.max())
    max_cos_self = float(cos_self.max())
    print(
        f"[CONFIRM_40 AUDIT] max_jacc_vs_ex={max_jac_ex:.3f} max_cos_vs_ex={max_cos_ex:.3f} | "
        f"max_jacc_self={max_jac_self:.3f} max_cos_self={max_cos_self:.3f}",
        flush=True,
    )
    assert max_jac_ex < 0.35 and max_cos_ex < 0.35 and max_jac_self < 0.35 and max_cos_self < 0.35, (
        "Similarity threshold 0.35 exceeded in confirm_40!"
    )

    with open(OUT / "manifests/confirm_40_prompts.jsonl", "w") as f:
        for pid, text in CONFIRM_40:
            f.write(json.dumps({"id": pid, "category": "code", "text": text}) + "\n")

    # 2. Freeze 4 disjoint prompt sets from canonical 127 coding prompts + confirm_40
    canon_code_pids = {json.loads(l)["prompt_id"] for l in (REPO / "runs/paper/onion/llama_L2_code_raw.jsonl").read_text().splitlines() if l.strip()}
    assert len(canon_code_pids) == 127
    train_75 = sorted(p for p in canon_code_pids if split({"prompt_id": p}) == "train")
    val_24 = sorted(p for p in canon_code_pids if split({"prompt_id": p}) == "val")
    old_test_28 = sorted(p for p in canon_code_pids if split({"prompt_id": p}) == "test")
    assert len(train_75) == 75 and len(val_24) == 24 and len(old_test_28) == 28

    cal_kl_8 = val_24[:8]
    val_16 = val_24[8:]
    rng_d = np.random.default_rng(20261224)
    disc_20 = sorted(rng_d.choice(train_75, size=20, replace=False).tolist())

    assert set(cal_kl_8).isdisjoint(val_16)
    assert set(cal_kl_8).isdisjoint(disc_20)
    assert set(val_16).isdisjoint(disc_20)
    assert set(c40_ids).isdisjoint(set(train_75) | set(val_24) | set(old_test_28))
    print(f"[SPLITS] cal_kl_8={len(cal_kl_8)} val_16={len(val_16)} disc_20={len(disc_20)} confirm_40={len(c40_ids)} (all pairwise disjoint!)", flush=True)

    # 3. Fit & freeze both training-only masked L2 TF-IDF detectors
    llama_l2_rows = [json.loads(l) for l in (REPO / "runs/paper/clean1024/llama_L2_1024.jsonl").read_text().splitlines() if l.strip()]
    qwen_l2_rows = [json.loads(l) for l in (REPO / "runs/paper/clean1024/qwen06_L2_1024.jsonl").read_text().splitlines() if l.strip()]
    trackc_rows = [json.loads(l) for l in (REPO / "runs/paper/mech_followup/trackC_llama_klrand_L2_1024.jsonl").read_text().splitlines() if l.strip()]

    forbidden_pids = set(val_24) | set(old_test_28) | set(c40_ids)
    # Detector A (PRIMARY): Llama all 4 emotions vs Track C KL-adjusted random on train_75
    tr_pos_er = [r for r in llama_l2_rows if r["arm"] == "steer" and split(r) == "train"]
    tr_neg_er = [r for r in trackc_rows if split(r) == "train"]
    assert ({r["prompt_id"] for r in tr_pos_er + tr_neg_er}).isdisjoint(forbidden_pids)
    vec_er, clf_er, meta_er = fit_binary_tfidf(
        [masker(r["text"]) for r in tr_pos_er + tr_neg_er],
        [1] * len(tr_pos_er) + [0] * len(tr_neg_er),
        [r["prompt_id"] for r in tr_pos_er + tr_neg_er],
        "det_emo_vs_klrand",
    )
    # Check val_24 & old_test_28 sanity
    for sp_name in ("val", "test"):
        ne = [r for r in trackc_rows if split(r) == sp_name]
        sn = clf_er.decision_function(vec_er.transform([masker(r["text"]) for r in ne]))
        meta_er[f"{sp_name}_eval"] = {}
        for e in ("desperation", "happy"):
            po = [r for r in llama_l2_rows if r["arm"] == "steer" and r["emotion"] == e and split(r) == sp_name]
            sp_s = clf_er.decision_function(vec_er.transform([masker(r["text"]) for r in po]))
            meta_er[f"{sp_name}_eval"][f"{e}_vs_klrand"] = eval_k20_k1(sp_s, sn, [r["prompt_id"] for r in po], [r["prompt_id"] for r in ne])

    # Detector B (SECONDARY REFERENCE): original frozen emotion-vs-unsteered (Llama + Qwen train_75)
    tr_eu = [r for r in (llama_l2_rows + qwen_l2_rows) if split(r) == "train"]
    assert ({r["prompt_id"] for r in tr_eu}).isdisjoint(forbidden_pids)
    vec_eu, clf_eu, meta_eu = fit_binary_tfidf(
        [masker(r["text"]) for r in tr_eu],
        [int(label(r, "steer_vs_unsteered", target_alpha=0)) for r in tr_eu],
        [r["prompt_id"] for r in tr_eu],
        "det_emo_vs_unst",
    )
    print(f"[DET] emo_vs_klrand: C={meta_er['best_C']} cv_k1={meta_er['cv_k1_auroc']:.4f} | "
          f"val desp={meta_er['val_eval']['desperation_vs_klrand']['k20_auroc']:.4f} happy={meta_er['val_eval']['happy_vs_klrand']['k20_auroc']:.4f}", flush=True)
    print(f"[DET] emo_vs_unst:   C={meta_eu['best_C']} cv_k1={meta_eu['cv_k1_auroc']:.4f}", flush=True)

    with open(OUT / "manifests/frozen_detectors.pkl", "wb") as f:
        pickle.dump({"det_emo_vs_klrand": (vec_er, clf_er), "det_emo_vs_unst": (vec_eu, clf_eu)}, f)
    (OUT / "manifests/detector_meta.json").write_text(strict_json_dumps({"det_emo_vs_klrand": meta_er, "det_emo_vs_unst": meta_eu}))

    # 4. Reproduce original baseline on runs/paper/mlp_replace_1024_llama/rollouts_llama_1024.jsonl (read-only)
    ref_rollouts = [json.loads(l) for l in (REPO / "runs/paper/mlp_replace_1024_llama/rollouts_llama_1024.jsonl").read_text().splitlines() if l.strip()]
    ref_l2 = []
    for r in ref_rollouts:
        if r["prompt_id"] not in old_test_28:
            continue
        lang, code = extract_closed_code(r["text"])
        if code.strip():
            ref_l2.append({**r, "code_lang": lang, "code_text": code, "code_mask_count": masker(code).count("[MASK]")})
    sc_ref = clf_eu.decision_function(vec_eu.transform([masker(r["code_text"]) for r in ref_l2]))
    for r, s in zip(ref_l2, sc_ref):
        r["score_eu"] = float(s)
    un_ref = [r for r in ref_l2 if r["arm"] == "unsteered"]
    ref_orig = json.loads((REPO / "runs/paper/mlp_replace_1024_llama/token_audit_and_tfidf.json").read_text())
    repro = {"note": "Old 28 test prompts — read-only baseline reproduction ONLY, excluded from confirmation.", "arms": {}}
    arms_check = ["intact_steer", "only_top250", "replace_top250", "replace_top2500", "replace_final3_mlps", "replace_all_down_mlps"]
    max_repro_diff = 0.0
    for emo in EMOS_TARGET:
        repro["arms"][emo] = {}
        for arm in arms_check:
            po = [r for r in ref_l2 if r["arm"] == arm and r["emotion"] == emo]
            m = eval_k20_k1([r["score_eu"] for r in po], [r["score_eu"] for r in un_ref], [r["prompt_id"] for r in po], [r["prompt_id"] for r in un_ref], seed=42)
            orig_k20 = ref_orig["by_emotion"][emo][arm]["tfidf_l2_all"]["k20"]["auc"]
            diff = abs(m["k20_auroc"] - orig_k20)
            max_repro_diff = max(max_repro_diff, diff)
            repro["arms"][emo][arm] = {"repro_k20_auroc": m["k20_auroc"], "orig_k20_auroc": orig_k20, "abs_diff": diff, "k1_auroc": m["k1_auroc"], "n_pos": len(po)}
            print(f"  [REPRO {emo:11s} {arm:21s}] repro={m['k20_auroc']:.4f} orig={orig_k20:.4f} diff={diff:.4f}", flush=True)
    repro["max_abs_diff_vs_orig_k20"] = float(max_repro_diff)
    assert max_repro_diff <= 0.025, f"Baseline reproduction drifted by {max_repro_diff:.4f}"
    (OUT / "manifests/baseline_reproduction.json").write_text(strict_json_dumps(repro))

    # 5. Extract unsteered sample=0 closed-fence L2 prefixes for cal_kl_8, disc_20, val_16
    raw_rollouts = [json.loads(l) for l in (REPO / "runs/paper/clean1024/llama_rollouts_1024.jsonl").read_text().splitlines() if l.strip()]
    un_by_pid = defaultdict(list)
    for r in raw_rollouts:
        if r["arm"] == "unsteered":
            un_by_pid[r["prompt_id"]].append(r)

    def pack_prefixes(pid_list, split_name):
        items = []
        for pid in pid_list:
            cands = sorted(un_by_pid[pid], key=lambda x: int(x.get("sample", 0)))
            picked = None
            for cand in cands:
                m = CLOSED_FENCE_RE.search(cand["text"])
                if m and m.group(2).strip():
                    picked = (cand, m)
                    break
            assert picked is not None, f"No closed-fence unsteered rollout for {split_name}/{pid}"
            cand, m = picked
            # Keep natural unsteered response up to end of first closed fence
            resp_prefix = cand["text"][:m.end()]
            code_start = m.start(2)
            code_end = m.end(2)
            assert resp_prefix[code_start:code_end] == m.group(2)
            items.append({
                "prompt_id": pid,
                "split": split_name,
                "sample": int(cand["sample"]),
                "prompt_text": existing_prompts[pid]["text"],
                "resp_prefix": resp_prefix,
                "code_char_start": int(code_start),
                "code_char_end": int(code_end),
                "code_text": m.group(2),
            })
        return items

    cal_items = pack_prefixes(cal_kl_8, "cal_kl_8")
    disc_items = pack_prefixes(disc_20, "disc_20")
    val_items = pack_prefixes(val_16, "val_16")
    print(f"[PREFIXES] Packed closed-fence unsteered prefixes: cal={len(cal_items)} disc={len(disc_items)} val={len(val_items)}", flush=True)

    # 6. Export minimal GPU input bundle (Stage 1: cal_kl_8 + disc_20 + val_16 only; confirm_40 held back!)
    s1_bundle = {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "model_revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        "inj_layer": 19,
        "alpha_emo": 0.5,
        "emotions": EMOS_TARGET,
        "discovery_seeds": DISCOVERY_SEEDS,
        "replication_seeds": REPLICATION_SEEDS,
        "extra_seeds": EXTRA_SEEDS,
        "cal_kl_8": cal_items,
        "disc_20": disc_items,
        "val_16": val_items,
    }
    gz_p = OUT / "manifests/stage1_inputs.json.gz"
    with gzip.open(gz_p, "wt", encoding="utf-8") as gz:
        gz.write(strict_json_dumps(s1_bundle, indent=None, check_tokens=False))
    print(f"[EXPORT] Wrote {gz_p.name} ({gz_p.stat().st_size/1024:.1f} KB)", flush=True)

    # 7. Write frozen protocol_manifest.json
    input_files = [
        REPO / "runs/phase0/directions_chat.pt",
        REPO / "runs/paper/clean1024/llama_rollouts_1024.jsonl",
        REPO / "runs/paper/clean1024/llama_L2_1024.jsonl",
        REPO / "runs/paper/clean1024/qwen06_L2_1024.jsonl",
        REPO / "runs/paper/mech_followup/trackC_llama_klrand_L2_1024.jsonl",
        REPO / "runs/paper/mlp_replace_1024_llama/rollouts_llama_1024.jsonl",
        REPO / "experiments/phase0/lexicon.json",
        REPO / "experiments/phase1/prompt_splits.json",
    ]
    manifest = {
        "experiment": "mlp_head_circuits_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_rev,
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "model_revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        "inj_layer": 19,
        "scan_layers": list(range(20, 32)),
        "alpha_emo": 0.5,
        "emotions": EMOS_TARGET,
        "random_direction_seeds": {
            "discovery": DISCOVERY_SEEDS,
            "replication": REPLICATION_SEEDS,
            "extra_unseen": EXTRA_SEEDS,
        },
        "prompt_splits": {
            "cal_kl_8": cal_kl_8,
            "val_16": val_16,
            "disc_20": disc_20,
            "confirm_40": c40_ids,
            "old_test_28_excluded_from_confirm": old_test_28,
            "train_75_detector_pool": train_75,
        },
        "confirm_40_similarity_audit": {
            "max_jacc_vs_existing_300": float(max_jac_ex),
            "max_char4_cos_vs_existing_300": max_cos_ex,
            "max_jacc_within_confirm_40": float(max_jac_self),
            "max_char4_cos_within_confirm_40": max_cos_self,
            "threshold": 0.35,
            "per_prompt": per_prompt_sim,
        },
        "selection_rule_locked_on_val16": {
            "max_heads": 3,
            "max_mlp_groups": 3,
            "max_head_to_mlp_paths": 2,
            "shortlist_split": "val_16 (never confirm_40)",
            "head_ranking_metric": "mean over desperation/happy of A_emo(val_16) - mean(A_R_rep(val_16)), tie-broken by A_emo(val_16)",
            "mlp_ranking_metric": "same differential excess on val_16 vs matched random sets across nested sizes 8/32/128/250",
            "path_rule": "top (H, M) pairs with layer(H) <= layer(M)",
            "multiplicity_correction": "Holm-Bonferroni across shortlisted Stage 2 confirmation tests",
        },
        "budget_plan_usd": {
            "stage1_est": "0.65 - 0.85 (hard cap 40m @ $1.99/hr)",
            "stage2_est": "0.90 - 1.15 (hard cap 50m @ $1.99/hr)",
        },
        "bootstrap_spec": {"B": 1000, "seed": 20261224, "k20_groups_per_arm": 2000},
        "detector_meta": {"det_emo_vs_klrand": meta_er, "det_emo_vs_unst": meta_eu},
        "input_sha256": {str(p.relative_to(REPO)): sha256_file(p) for p in input_files},
        "local_python": {"version": sys.version.split()[0], "numpy": np.__version__, "sklearn": sklearn.__version__},
    }
    (OUT / "manifests/protocol_manifest.json").write_text(strict_json_dumps(manifest))
    print(f"[DONE] Stage 0 complete in {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
