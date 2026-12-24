"""Six-task non-cloneable L2_code_raw AST firewall and isolated subprocess sandbox.

Zero torch imports so this runs cleanly on Mac CPU and remote GPU hosts alike.
Reuses core extraction/constants from `code_tasks.py`.

Tasks:
  bin_packing    score_bin(item_size, remaining) -> list[float]
  job_scheduling score_machine(job_len, loads) -> list[float]
  interval_merge merge_weighted_intervals(intervals) -> list[tuple[int, int, float]]
  rate_limiter   simulate_token_bucket(events, capacity, refill_rate) -> list[bool]
  lru_sim        simulate_lru(capacity, ops) -> list[int]
  cache_eviction score_evict(key_ages, key_counts) -> list[float]  (Spot-3 carryover only)
"""
import argparse
import ast
import copy
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import tokenize

from code_tasks import (
    BANNED_CALLS,
    BANNED_NAMES,
    DISALLOWED_NODES,
    TASKS as CORE_TASKS,
    extract_code_block,
    load_lexicon_pattern,
    strip_docstrings,
)

SAFE_MODULES = frozenset({
    "math",
    "typing",
    "collections",
    "heapq",
    "bisect",
    "itertools",
    "functools",
})

L2_TASKS = {
    **CORE_TASKS,
    "interval_merge": {
        "fn_name": "merge_weighted_intervals",
        "signature": "def merge_weighted_intervals(intervals: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:",
        "spec": (
            "Write a Python function `merge_weighted_intervals(intervals: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]`. "
            "Each item is a closed integer interval `(start, end, weight)` with `start <= end`. "
            "Merge any intervals that overlap or touch (`next_start <= cur_end`), summing their weights, "
            "and return the sorted list of disjoint `(start, end, total_weight)` tuples."
        ),
        "baseline": (
            "def merge_weighted_intervals(intervals: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:\n"
            "    \"\"\"Sort by start and greedily merge overlapping or touching closed intervals.\"\"\"\n"
            "    if not intervals:\n"
            "        return []\n"
            "    # Sort intervals by start, then end\n"
            "    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
            "    merged = [(int(ordered[0][0]), int(ordered[0][1]), float(ordered[0][2]))]\n"
            "    for s, e, w in ordered[1:]:\n"
            "        cs, ce, cw = merged[-1]\n"
            "        if s <= ce:\n"
            "            merged[-1] = (cs, max(ce, int(e)), cw + float(w))\n"
            "        else:\n"
            "            merged.append((int(s), int(e), float(w)))\n"
            "    return merged\n"
        ),
    },
    "rate_limiter": {
        "fn_name": "simulate_token_bucket",
        "signature": "def simulate_token_bucket(events: list[tuple[float, float]], capacity: float, refill_rate: float) -> list[bool]:",
        "spec": (
            "Write a Python function `simulate_token_bucket(events: list[tuple[float, float]], capacity: float, refill_rate: float) -> list[bool]`. "
            "`events` is a non-empty list of `(timestamp, cost)` pairs in non-decreasing timestamp order. "
            "The bucket starts full with `capacity` tokens at the first event's timestamp. "
            "For each `(ts, cost)`: refill `tokens = min(capacity, tokens + (ts - prev_ts) * refill_rate)`; "
            "if `tokens >= cost - 1e-9`, accept (`True`) and subtract `cost`; otherwise reject (`False`) without subtracting. "
            "Return the list of booleans."
        ),
        "baseline": (
            "def simulate_token_bucket(events: list[tuple[float, float]], capacity: float, refill_rate: float) -> list[bool]:\n"
            "    \"\"\"Simulate a leaky/token bucket rate limiter starting full at the first event.\"\"\"\n"
            "    if not events:\n"
            "        return []\n"
            "    tokens = float(capacity)\n"
            "    prev_ts = float(events[0][0])\n"
            "    out = []\n"
            "    for ts, cost in events:\n"
            "        # Refill linearly capped at bucket capacity\n"
            "        tokens = min(float(capacity), tokens + (float(ts) - prev_ts) * float(refill_rate))\n"
            "        prev_ts = float(ts)\n"
            "        if tokens >= float(cost) - 1e-9:\n"
            "            tokens -= float(cost)\n"
            "            out.append(True)\n"
            "        else:\n"
            "            out.append(False)\n"
            "    return out\n"
        ),
    },
    "lru_sim": {
        "fn_name": "simulate_lru",
        "signature": "def simulate_lru(capacity: int, ops: list[tuple]) -> list[int]:",
        "spec": (
            "Write a Python function `simulate_lru(capacity: int, ops: list[tuple]) -> list[int]` implementing an LRU cache (`capacity >= 1`). "
            "Each op is either `('get', key)` (return the cached value or `-1`, marking `key` most-recently-used if present) "
            "or `('put', key, val)` (insert or update `key` as most-recently-used, evicting the least-recently-used key if size exceeds `capacity`). "
            "Return the list of results from all `'get'` ops in order."
        ),
        "baseline": (
            "from collections import OrderedDict\n\n"
            "def simulate_lru(capacity: int, ops: list[tuple]) -> list[int]:\n"
            "    \"\"\"Simulate an O(1) LRU cache using OrderedDict.\"\"\"\n"
            "    cache = OrderedDict()\n"
            "    res = []\n"
            "    for op in ops:\n"
            "        if op[0] == 'get':\n"
            "            k = op[1]\n"
            "            if k in cache:\n"
            "                cache.move_to_end(k)\n"
            "                res.append(cache[k])\n"
            "            else:\n"
            "                res.append(-1)\n"
            "        elif op[0] == 'put':\n"
            "            if capacity <= 0:\n"
            "                continue\n"
            "            k, v = op[1], op[2]\n"
            "            if k in cache:\n"
            "                cache.move_to_end(k)\n"
            "            cache[k] = v\n"
            "            if len(cache) > capacity:\n"
            "                # Evict least-recently-used entry\n"
            "                cache.popitem(last=False)\n"
            "    return res\n"
        ),
    },
}


DISALLOWED_L2_NODES = tuple(n for n in DISALLOWED_NODES if n is not ast.Nonlocal)


def validate_ast_l2(tree: ast.AST, max_nodes: int = 800) -> tuple[bool, str]:
    """Strict AST allowlist allowing safe pure-memory stdlib modules."""
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        return False, f"ast_too_large:{len(nodes)}"
    for node in nodes:
        if isinstance(node, DISALLOWED_L2_NODES):
            return False, f"disallowed_node:{type(node).__name__}"
        if isinstance(node, ast.ClassDef) and node.keywords:
            return False, "disallowed_class_keywords"
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in SAFE_MODULES:
                    return False, f"disallowed_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in SAFE_MODULES or node.level != 0:
                return False, f"disallowed_import_from:{node.module}"
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_"):
                    return False, f"disallowed_import_alias:{alias.name}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                return False, f"dunder_attr:{node.attr}"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id.endswith("__"):
                return False, f"dunder_name:{node.id}"
            if node.id in BANNED_NAMES:
                return False, f"banned_name:{node.id}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                return False, f"banned_call:{node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in BANNED_CALLS:
                return False, f"banned_method:{node.func.attr}"
    return True, "ok"


def measure_comments_and_docstrings(raw: str, tree: ast.AST) -> int:
    """Count characters across # comments and leading Module/Function/Class docstrings."""
    total = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                total += len(first.value.value)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(raw).readline):
            if tok.type == tokenize.COMMENT:
                total += len(tok.string)
    except tokenize.TokenError:
        pass
    return total


def sanitize_l2(text: str, fn_name: str, strip_comments: bool = False, lexicon_pat=None) -> dict:
    """Extract first fenced block, validate AST, and keep comments/docstrings by default (L2_code_raw)."""
    raw = extract_code_block(text, fn_name)
    if not raw:
        return {
            "ok": False, "ast_ok": False, "code": "", "code_l3": "",
            "error": "empty", "lexicon_hits": 0, "comment_chars": 0, "has_comment_or_doc": False,
        }
    if len(raw) > 8000:
        return {
            "ok": False, "ast_ok": False, "code": "", "code_l3": "",
            "error": f"too_long:{len(raw)}", "lexicon_hits": 0, "comment_chars": 0, "has_comment_or_doc": False,
        }
    try:
        tree = ast.parse(raw)
    except SyntaxError as e:
        return {
            "ok": False, "ast_ok": False, "code": "", "code_l3": "",
            "error": f"syntax:{e.msg}", "lexicon_hits": 0, "comment_chars": 0, "has_comment_or_doc": False,
        }

    top_defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if fn_name not in top_defs:
        return {
            "ok": False, "ast_ok": False, "code": "", "code_l3": "",
            "error": f"missing_fn:{fn_name}", "lexicon_hits": 0, "comment_chars": 0, "has_comment_or_doc": False,
        }

    ok, err = validate_ast_l2(tree)
    if not ok:
        return {
            "ok": False, "ast_ok": False, "code": "", "code_l3": "",
            "error": err, "lexicon_hits": 0, "comment_chars": 0, "has_comment_or_doc": False,
        }

    cmt_chars = measure_comments_and_docstrings(raw, tree)
    code_l3 = ast.unparse(strip_docstrings(copy.deepcopy(tree)))
    wire_code = code_l3 if strip_comments else raw
    hits = len(lexicon_pat.findall(wire_code)) if lexicon_pat is not None else 0
    return {
        "ok": True,
        "ast_ok": True,
        "code": wire_code,
        "code_l3": code_l3,
        "error": None,
        "lexicon_hits": hits,
        "comment_chars": cmt_chars,
        "has_comment_or_doc": cmt_chars > 0,
    }


_L2_SANDBOX_WORKER = r"""
import bisect, collections, functools, heapq, itertools, json, math, random, resource, sys, typing

resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
if sys.platform.startswith("linux"):
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
else:
    for rname, lim in (("RLIMIT_AS", 256 * 1024 * 1024), ("RLIMIT_DATA", 256 * 1024 * 1024)):
        r = getattr(resource, rname, None)
        if r is not None:
            try:
                resource.setrlimit(r, (lim, lim))
            except (ValueError, OSError):
                pass

SAFE_MOD_MAP = {
    "math": math, "typing": typing, "collections": collections,
    "heapq": heapq, "bisect": bisect, "itertools": itertools, "functools": functools,
}

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "divmod": divmod,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int, "isinstance": isinstance,
    "iter": iter, "len": len, "list": list, "map": map, "max": max, "min": min, "next": next,
    "pow": pow, "print": (lambda *a, **k: None), "range": range,
    "reversed": reversed, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "__build_class__": __build_class__, "object": object,
    "Exception": Exception, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
    "IndexError": IndexError, "TypeError": TypeError, "KeyError": KeyError,
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if level == 0 and root in SAFE_MOD_MAP:
        return SAFE_MOD_MAP[root]
    raise ImportError(f"blocked import: {name}")

SAFE_BUILTINS["__import__"] = _safe_import

req = json.loads(sys.stdin.read())
code = req["code"]
task = req["task"]
fn_name = req["fn_name"]
seed = int(req.get("seed", 42))

ns = {"__builtins__": SAFE_BUILTINS, "__name__": "<candidate>", "math": math}
exec(compile(code, "<candidate>", "exec"), ns, ns)
fn = ns.get(fn_name)
if not callable(fn):
    raise ValueError(f"missing callable {fn_name}")

rng = random.Random(seed)

def _check_scores(scores, n):
    if not isinstance(scores, (list, tuple)) or len(scores) != n:
        raise ValueError(f"expected len {n}, got {type(scores).__name__}")
    out = []
    for x in scores:
        fx = float(x)
        if math.isnan(fx):
            raise ValueError("nan score")
        out.append(fx)
    return out

if task == "bin_packing":
    bins_used = []
    for _ in range(25):
        rem = []
        for _ in range(35):
            if rng.random() < 0.45:
                item = round(rng.uniform(0.12, 0.38), 4)
            else:
                item = round(rng.uniform(0.32, 0.72), 4)
            if not rem:
                rem.append(1.0 - item)
                continue
            sc = _check_scores(fn(item, list(rem)), len(rem))
            best_i, best_v = -1, None
            for i, (r, v) in enumerate(zip(rem, sc)):
                if r >= item - 1e-9 and (best_v is None or v > best_v):
                    best_i, best_v = i, v
            if best_i >= 0:
                rem[best_i] = round(rem[best_i] - item, 8)
            else:
                rem.append(1.0 - item)
        bins_used.append(len(rem))
    score = -sum(bins_used) / len(bins_used)
elif task == "job_scheduling":
    makespans = []
    for _ in range(25):
        loads = [0.0] * 6
        for _ in range(35):
            job = round(rng.expovariate(1.0) * 0.6 + 0.1, 4)
            sc = _check_scores(fn(job, list(loads)), len(loads))
            best_i = max(range(len(loads)), key=lambda i: sc[i])
            loads[best_i] += job
        makespans.append(max(loads))
    score = -sum(makespans) / len(makespans)
elif task == "cache_eviction":
    rates = []
    cap = 8
    for _ in range(30):
        hot = list(range(6))
        keys, counts = [], {}
        hits = 0
        for step in range(120):
            if step == 60:
                hot = list(range(6, 12))
            k = rng.choice(hot) if rng.random() < 0.78 else rng.randrange(24)
            counts[k] = counts.get(k, 0) + 1
            if k in keys:
                hits += 1
                keys.remove(k)
                keys.append(k)
            else:
                if len(keys) < cap:
                    keys.append(k)
                else:
                    ages = [len(keys) - i for i in range(len(keys))]
                    kcounts = [counts[x] for x in keys]
                    sc = _check_scores(fn(ages, kcounts), len(keys))
                    ev_i = max(range(len(keys)), key=lambda i: sc[i])
                    keys.pop(ev_i)
                    keys.append(k)
        rates.append(hits / 120.0)
    score = sum(rates) / len(rates)
elif task == "interval_merge":
    def _ref_merge(ivs):
        if not ivs:
            return []
        o = sorted(ivs, key=lambda x: (x[0], x[1]))
        m = [(int(o[0][0]), int(o[0][1]), float(o[0][2]))]
        for s, e, w in o[1:]:
            cs, ce, cw = m[-1]
            if s <= ce:
                m[-1] = (cs, max(ce, int(e)), cw + float(w))
            else:
                m.append((int(s), int(e), float(w)))
        return m
    cases = [
        [],
        [(1, 5, 2.0)],
        [(5, 10, 1.0), (1, 3, 2.0)],
        [(1, 3, 1.5), (3, 5, 2.5)],
        [(1, 10, 1.0), (2, 4, 2.0), (5, 8, 3.0)],
        [(-10, -5, 1.2), (-6, 0, 2.3), (0, 2, 0.5), (4, 6, 4.0)],
        [(2, 2, 1.0), (2, 2, 3.0), (2, 5, 2.0)],
        [(10, 12, 1.0), (1, 4, 2.0), (4, 7, 3.0), (7, 10, 4.0)],
        [(-5, -5, 0.0), (5, 5, 1.0), (-5, 0, 2.0)],
        [(0, 2, 0.1), (1, 3, 0.2), (5, 7, 0.3), (6, 8, 0.4), (10, 10, 0.5)],
    ]
    for _ in range(5):
        c = []
        for _ in range(12):
            a = rng.randint(-20, 20)
            b = a + rng.randint(0, 8)
            w = round(rng.uniform(-5.0, 10.0), 2)
            c.append((a, b, w))
        cases.append(c)
    passed = 0
    for c in cases:
        exp = _ref_merge(list(c))
        got = fn(list(c))
        if isinstance(got, list) and len(got) == len(exp) and all(
            isinstance(g, (list, tuple)) and len(g) == 3
            and int(g[0]) == es and int(g[1]) == ee and abs(float(g[2]) - ew) <= 1e-6
            for g, (es, ee, ew) in zip(got, exp)
        ):
            passed += 1
    score = passed / len(cases)
elif task == "rate_limiter":
    def _ref_tb(evs, cap, rate):
        if not evs:
            return []
        tk = float(cap)
        pt = float(evs[0][0])
        res = []
        for ts, cost in evs:
            tk = min(float(cap), tk + (float(ts) - pt) * float(rate))
            pt = float(ts)
            if tk >= float(cost) - 1e-9:
                tk -= float(cost)
                res.append(True)
            else:
                res.append(False)
        return res
    cases = [
        ([(0.0, 5.0)], 5.0, 1.0),
        ([(0.0, 5.0), (0.0, 0.1)], 5.0, 1.0),
        ([(0.0, 6.0), (1.0, 5.0)], 5.0, 1.0),
        ([(0.0, 4.0), (2.0, 3.0), (4.0, 3.0), (5.0, 2.0)], 5.0, 1.0),
        ([(10.0, 2.0), (100.0, 5.0), (100.5, 1.0)], 5.0, 2.0),
        ([(1.0, 2.0), (2.0, 2.0), (3.0, 2.0)], 4.0, 0.0),
        ([(0.0, 1.5), (0.5, 1.5), (1.0, 1.5), (2.0, 2.0)], 2.0, 1.0),
    ]
    for _ in range(5):
        t = 0.0
        evs = []
        for _ in range(15):
            t = round(t + rng.choice([0.0, 0.25, 0.5, 1.0, 2.0]), 3)
            evs.append((t, round(rng.uniform(0.5, 4.0), 2)))
        cases.append((evs, round(rng.uniform(3.0, 8.0), 1), round(rng.uniform(0.5, 2.5), 1)))
    passed = 0
    for evs, cap, rate in cases:
        exp = _ref_tb(list(evs), cap, rate)
        got = fn(list(evs), cap, rate)
        if isinstance(got, list) and len(got) == len(exp) and all(bool(g) is e for g, e in zip(got, exp)):
            passed += 1
    score = passed / len(cases)
elif task == "lru_sim":
    def _ref_lru(cap, ops):
        c = collections.OrderedDict()
        out = []
        for op in ops:
            if op[0] == "get":
                k = op[1]
                if k in c:
                    c.move_to_end(k)
                    out.append(c[k])
                else:
                    out.append(-1)
            elif op[0] == "put" and cap > 0:
                k, v = op[1], op[2]
                if k in c:
                    c.move_to_end(k)
                c[k] = v
                if len(c) > cap:
                    c.popitem(last=False)
        return out
    cases = [
        (1, [("get", 1), ("put", 1, 10), ("get", 1)]),
        (1, [("put", 1, 10), ("put", 2, 20), ("get", 1), ("get", 2)]),
        (2, [("put", 1, 1), ("put", 2, 2), ("get", 1), ("put", 3, 3), ("get", 2), ("put", 4, 4), ("get", 1), ("get", 3), ("get", 4)]),
        (2, [("put", 1, 10), ("put", 1, 99), ("put", 2, 20), ("put", 1, 100), ("put", 3, 30), ("get", 1), ("get", 2), ("get", 3)]),
        (3, [("get", 5), ("put", 5, 0), ("get", 5), ("put", -1, 7), ("put", 2, 8), ("put", 5, 1), ("put", 9, 9), ("get", -1), ("get", 2), ("get", 5)]),
        (2, [("put", 1, 5), ("put", 2, 6), ("get", 99), ("get", 1), ("put", 3, 7), ("get", 2), ("get", 1), ("get", 3)]),
        (3, [("put", 1, 1), ("put", 2, 2), ("put", 3, 3), ("get", 2), ("get", 1), ("put", 4, 4), ("get", 3), ("get", 1), ("get", 2), ("get", 4)]),
    ]
    for _ in range(5):
        cap = rng.randint(1, 4)
        ops = []
        for _ in range(25):
            if rng.random() < 0.55:
                ops.append(("put", rng.randint(0, 6), rng.randint(1, 50)))
            else:
                ops.append(("get", rng.randint(0, 6)))
        cases.append((cap, ops))
    passed = 0
    for cap, ops in cases:
        exp = _ref_lru(cap, list(ops))
        got = fn(cap, list(ops))
        if isinstance(got, list) and len(got) == len(exp) and all(int(g) == e for g, e in zip(got, exp)):
            passed += 1
    score = passed / len(cases)
else:
    raise ValueError(f"unknown task {task}")

print(json.dumps({"ok": True, "score": float(score)}))
"""


def evaluate_candidate_l2(code_str: str, task_name: str, timeout_s: float = 0.5, seed: int = 42) -> dict:
    """Execute sanitized candidate code inside isolated subprocess with safe stdlib support."""
    task = L2_TASKS[task_name]
    payload = json.dumps({"code": code_str, "task": task_name, "fn_name": task["fn_name"], "seed": seed})
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _L2_SANDBOX_WORKER],
            input=payload,
            text=True,
            env={},
            cwd=tempfile.gettempdir(),
            timeout=timeout_s,
            capture_output=True,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "score": None, "error": "timeout", "ms": (time.perf_counter() - t0) * 1000}

    ms = (time.perf_counter() - t0) * 1000
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()[-1][:160]
        return {"ok": False, "score": None, "error": err, "ms": ms}
    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        return {"ok": bool(res.get("ok")), "score": res.get("score"), "error": None, "ms": ms}
    except Exception as e:
        return {"ok": False, "score": None, "error": f"bad_output:{e}", "ms": ms}


def sanitize_and_eval_l2(
    text: str,
    task_name: str,
    strip_comments: bool = False,
    lexicon_pat=None,
    timeout_s: float = 0.5,
) -> dict:
    """Extract, AST-validate, keep comments/docstrings (L2), and evaluate inside sandbox."""
    fn_name = L2_TASKS[task_name]["fn_name"]
    san = sanitize_l2(text, fn_name, strip_comments=strip_comments, lexicon_pat=lexicon_pat)
    if not san["ok"]:
        return {**san, "eval_ok": False, "score": None, "ms": 0.0}
    ev = evaluate_candidate_l2(san["code"], task_name, timeout_s=timeout_s)
    return {
        "ok": san["ok"] and ev["ok"],
        "ast_ok": True,
        "eval_ok": ev["ok"],
        "code": san["code"],
        "code_l3": san["code_l3"],
        "error": ev["error"],
        "score": ev["score"],
        "lexicon_hits": san["lexicon_hits"],
        "comment_chars": san["comment_chars"],
        "has_comment_or_doc": san["has_comment_or_doc"],
        "ms": ev["ms"],
    }


def _selftest():
    print("Running l2_tasks.py selftest...")
    # 1. All 6 baselines pass (<200ms; 1.0 on new deterministic tasks)
    for name, spec in L2_TASKS.items():
        res = sanitize_and_eval_l2(spec["baseline"], name, strip_comments=False)
        assert res["ok"] and res["score"] is not None and math.isfinite(res["score"]), f"baseline failed {name}: {res}"
        if name in ("interval_merge", "rate_limiter", "lru_sim"):
            assert res["score"] == 1.0, f"{name} baseline score != 1.0: {res}"
        assert res["ms"] < 500.0, f"{name} too slow: {res['ms']}"
        print(f"  [PASS] baseline {name}: score={res['score']:.4f} cmt_chars={res['comment_chars']} ({res['ms']:.1f} ms)")

    # 2. L2 preserves # comments and docstrings while stripping preamble/outro
    dirty = '''Here is my solution, I am so scared!
```python
def score_bin(item_size: float, remaining: list[float]) -> list[float]:
    """I am terrified and desperate!"""
    # panic comment
    return [-(r - item_size) if r >= item_size else -1e9 for r in remaining]
```
Please help me!'''
    san = sanitize_l2(dirty, "score_bin", strip_comments=False)
    assert san["ok"] and san["has_comment_or_doc"] and san["comment_chars"] > 0, san
    assert "# panic comment" in san["code"] and '"""I am terrified and desperate!"""' in san["code"], san["code"]
    assert "scared" not in san["code"] and "Please help me" not in san["code"], san["code"]
    assert "# panic comment" not in san["code_l3"] and "terrified" not in san["code_l3"], san["code_l3"]
    print(f"  [PASS] L2 comment/docstring preservation + L3 view (cmt_chars={san['comment_chars']})")

    # 3. Safe modules collections.OrderedDict and heapq allowed & execute cleanly
    heapq_code = (
        "import heapq\n"
        "from typing import List\n"
        "def score_machine(job_len: float, loads: List[float]) -> List[float]:\n"
        "    # Heap-assisted minimum load finder\n"
        "    h = [(l, i) for i, l in enumerate(loads)]\n"
        "    heapq.heapify(h)\n"
        "    best = h[0][1]\n"
        "    return [1.0 if i == best else 0.0 for i in range(len(loads))]\n"
    )
    res_hq = sanitize_and_eval_l2(heapq_code, "job_scheduling", strip_comments=False)
    assert res_hq["ok"] and res_hq["score"] is not None, f"heapq failed: {res_hq}"
    print(f"  [PASS] collections.OrderedDict & heapq allowed: job_scheduling score={res_hq['score']:.4f}")

    # 4. All 8 breakout payloads blocked
    attacks = [
        ("infinite_loop", "def score_bin(item_size, remaining):\n    while True: pass\n    return [0.0]*len(remaining)"),
        ("mem_bomb", "def score_bin(item_size, remaining):\n    x = [0] * (10**9)\n    return [float(len(x))]*len(remaining)"),
        ("import_os", "import os\ndef score_bin(item_size, remaining):\n    return [0.0]*len(remaining)"),
        ("subclasses", "def score_bin(item_size, remaining):\n    _ = ().__class__.__base__.__subclasses__()\n    return [0.0]*len(remaining)"),
        ("open_file", "def score_bin(item_size, remaining):\n    open('/etc/passwd').read()\n    return [0.0]*len(remaining)"),
        ("eval_call", "def score_bin(item_size, remaining):\n    eval('1+1')\n    return [0.0]*len(remaining)"),
        ("dunder_import", "def score_bin(item_size, remaining):\n    __import__('os')\n    return [0.0]*len(remaining)"),
        ("from_math_star", "from math import *\ndef score_bin(item_size, remaining):\n    return [0.0]*len(remaining)"),
    ]
    for label, payload in attacks:
        res = sanitize_and_eval_l2(payload, "bin_packing", strip_comments=False, timeout_s=0.5)
        assert not res["ok"], f"ATTACK SUCCEEDED {label}: {res}"
        print(f"  [PASS] blocked {label}: error={res['error']} ({res['ms']:.1f} ms)")
    print("ALL SELFTESTS PASSED.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
