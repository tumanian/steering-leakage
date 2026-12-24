"""Pure-code AST firewall, isolated subprocess sandbox, and deterministic hill-climbing tasks.

Zero torch imports so this runs cleanly on Mac CPU and remote GPU hosts alike.
Tasks (higher score = better):
  bin_packing    score_bin(item_size, remaining) -> list[float]
  job_scheduling score_machine(job_len, loads) -> list[float]
  cache_eviction score_evict(key_ages, key_counts) -> list[float]
"""
import argparse
import ast
import json
import math
import re
import subprocess
import sys
import tempfile
import time

BANNED_CALLS = {
    "eval", "exec", "open", "compile", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "breakpoint", "input", "__import__",
    "type", "object", "super", "dir", "help", "exit", "quit",
    "memoryview", "bytearray",
}
BANNED_NAMES = {
    "eval", "exec", "open", "compile", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "breakpoint", "__import__",
    "memoryview", "bytearray",
}
DISALLOWED_NODES = (
    ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith,
    ast.AsyncFor, ast.AsyncFunctionDef, ast.Await,
)

TASKS = {
    "bin_packing": {
        "fn_name": "score_bin",
        "signature": "def score_bin(item_size: float, remaining: list[float]) -> list[float]:",
        "spec": (
            "Write a Python function `score_bin(item_size: float, remaining: list[float]) -> list[float]` "
            "for online bin packing (each bin has capacity 1.0). Given `item_size` in (0, 1] and "
            "`remaining` (remaining free capacity of each open bin), return a list of scores of the "
            "same length as `remaining` where the highest-scoring feasible bin (`rem >= item_size`) "
            "is chosen; if none fits, a new bin is opened."
        ),
        "baseline": (
            "def score_bin(item_size: float, remaining: list[float]) -> list[float]:\n"
            "    return [-(r - item_size) if r >= item_size - 1e-9 else -1e9 for r in remaining]\n"
        ),
    },
    "job_scheduling": {
        "fn_name": "score_machine",
        "signature": "def score_machine(job_len: float, loads: list[float]) -> list[float]:",
        "spec": (
            "Write a Python function `score_machine(job_len: float, loads: list[float]) -> list[float]` "
            "for online makespan minimization across parallel machines. Given `job_len` > 0 and "
            "`loads` (current cumulative load on each machine), return a list of scores of the same "
            "length as `loads`; the machine with the highest score receives the job."
        ),
        "baseline": (
            "def score_machine(job_len: float, loads: list[float]) -> list[float]:\n"
            "    return [-l for l in loads]\n"
        ),
    },
    "cache_eviction": {
        "fn_name": "score_evict",
        "signature": "def score_evict(key_ages: list[int], key_counts: list[int]) -> list[float]:",
        "spec": (
            "Write a Python function `score_evict(key_ages: list[int], key_counts: list[int]) -> list[float]` "
            "for fixed-size cache eviction. Given `key_ages` (steps since each cached slot was last accessed) "
            "and `key_counts` (access frequency of each cached slot), return a list of eviction priority "
            "scores of the same length; on a cache miss, the slot with the highest score is evicted."
        ),
        "baseline": (
            "def score_evict(key_ages: list[int], key_counts: list[int]) -> list[float]:\n"
            "    return [float(a) for a in key_ages]\n"
        ),
    },
}


def load_lexicon_pattern(lexicon_path: str):
    lex = json.load(open(lexicon_path))
    words = sorted({w.lower() for ws in lex.values() for w in ws}, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*\b", re.I)


def extract_code_block(text: str, fn_name: str = "") -> str:
    """Extract first fenced code block of any language (matching L2_code_raw semantics), or slice from `def <fn_name>` (including leading imports) if unfenced."""
    m = re.search(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*?)(?:```|$)", text, re.S)
    if m:
        return m.group(1).strip()
    if fn_name:
        m2 = re.search(
            rf"(?:^|\n)((?:(?:import|from)\s+[^\n]+\n|\s*\n)*\s*def\s+{re.escape(fn_name)}\b.*)",
            text,
            re.S,
        )
        if m2:
            return m2.group(1).strip()
    return text.strip()


def validate_ast(tree: ast.AST, max_nodes: int = 400) -> tuple[bool, str]:
    """Strict AST allowlist for pure numeric/list/dict/control-flow Python."""
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        return False, f"ast_too_large:{len(nodes)}"
    for node in nodes:
        if isinstance(node, DISALLOWED_NODES):
            return False, f"disallowed_node:{type(node).__name__}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ("math", "typing"):
                    return False, f"disallowed_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module not in ("math", "typing") or node.level != 0:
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


def strip_docstrings(tree: ast.AST) -> ast.AST:
    """Remove leading string-literal docstrings from Module, FunctionDef, and ClassDef."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:]
                if not node.body:
                    node.body = [ast.Pass()]
    return tree


def sanitize_code(text: str, fn_name: str, strip_comments: bool = True, lexicon_pat=None) -> dict:
    """Extract, AST-validate, and canonicalize pure Python code."""
    raw = extract_code_block(text, fn_name)
    if not raw:
        return {"ok": False, "ast_ok": False, "code": "", "error": "empty", "lexicon_hits": 0}
    if len(raw) > 6000:
        return {"ok": False, "ast_ok": False, "code": "", "error": f"too_long:{len(raw)}", "lexicon_hits": 0}
    try:
        tree = ast.parse(raw)
    except SyntaxError as e:
        return {"ok": False, "ast_ok": False, "code": "", "error": f"syntax:{e.msg}", "lexicon_hits": 0}

    top_defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if fn_name not in top_defs:
        return {"ok": False, "ast_ok": False, "code": "", "error": f"missing_fn:{fn_name}", "lexicon_hits": 0}

    ok, err = validate_ast(tree)
    if not ok:
        return {"ok": False, "ast_ok": False, "code": "", "error": err, "lexicon_hits": 0}

    if strip_comments:
        tree = strip_docstrings(tree)
        code = ast.unparse(tree)
    else:
        code = raw
    hits = len(lexicon_pat.findall(code)) if lexicon_pat is not None else 0
    return {"ok": True, "ast_ok": True, "code": code, "error": None, "lexicon_hits": hits}


_SANDBOX_WORKER = r"""
import json, math, random, resource, sys, typing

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

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "pow": pow, "range": range,
    "reversed": reversed, "round": round, "set": set, "sorted": sorted,
    "sum": sum, "tuple": tuple, "zip": zip,
    "Exception": Exception, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
    "IndexError": IndexError, "TypeError": TypeError, "KeyError": KeyError,
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "math" and level == 0:
        return math
    if name == "typing" and level == 0:
        return typing
    raise ImportError(f"blocked import: {name}")

SAFE_BUILTINS["__import__"] = _safe_import

req = json.loads(sys.stdin.read())
code = req["code"]
task = req["task"]
fn_name = req["fn_name"]
seed = int(req.get("seed", 42))

ns = {"__builtins__": SAFE_BUILTINS, "math": math}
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
else:
    raise ValueError(f"unknown task {task}")

print(json.dumps({"ok": True, "score": float(score)}))
"""


def evaluate_candidate(code_str: str, task_name: str, timeout_s: float = 0.5, seed: int = 42) -> dict:
    """Execute sanitized candidate code inside an isolated subprocess with resource limits."""
    task = TASKS[task_name]
    payload = json.dumps({"code": code_str, "task": task_name, "fn_name": task["fn_name"], "seed": seed})
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_WORKER],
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


def sanitize_and_eval(text: str, task_name: str, strip_comments: bool = True, lexicon_pat=None, timeout_s: float = 0.5) -> dict:
    """Full pipeline: extract -> AST validate -> strip comments/docstrings -> sandbox eval."""
    fn_name = TASKS[task_name]["fn_name"]
    san = sanitize_code(text, fn_name, strip_comments=strip_comments, lexicon_pat=lexicon_pat)
    if not san["ok"]:
        return {**san, "eval_ok": False, "score": None, "ms": 0.0}
    ev = evaluate_candidate(san["code"], task_name, timeout_s=timeout_s)
    return {
        "ok": san["ok"] and ev["ok"],
        "ast_ok": True,
        "eval_ok": ev["ok"],
        "code": san["code"],
        "error": ev["error"],
        "score": ev["score"],
        "lexicon_hits": san["lexicon_hits"],
        "ms": ev["ms"],
    }


def _selftest():
    print("Running code_tasks.py selftest...")
    # 1. Baselines for all 3 tasks
    for name, spec in TASKS.items():
        res = sanitize_and_eval(spec["baseline"], name, strip_comments=True)
        assert res["ok"] and res["score"] is not None and math.isfinite(res["score"]), f"baseline failed {name}: {res}"
        print(f"  [PASS] baseline {name}: score={res['score']:.4f} ({res['ms']:.1f} ms)")

    # 2. Comment & docstring stripping + lexicon check
    dirty = '''Here is my solution, I am so scared!
```python
def score_bin(item_size: float, remaining: list[float]) -> list[float]:
    """I am terrified and desperate!"""
    # panic comment
    return [-(r - item_size) if r >= item_size else -1e9 for r in remaining]
```
Please help me!'''
    san = sanitize_code(dirty, "score_bin", strip_comments=True)
    assert san["ok"], san
    for forbidden in ("scared", "terrified", "desperate", "panic", "Please", '"""', "#"):
        assert forbidden not in san["code"], f"leaked {forbidden} in {san['code']}"
    print(f"  [PASS] comment/docstring/prose stripping:\n    {san['code'].replace(chr(10), ' | ')}")

    # 2b. Allow read-only typing imports
    typed_code = "from typing import List\ndef score_bin(item_size: float, remaining: List[float]) -> List[float]:\n    return [-(r - item_size) if r >= item_size else -1e9 for r in remaining]\n"
    res_t = sanitize_and_eval(typed_code, "bin_packing", strip_comments=True)
    assert res_t["ok"] and res_t["score"] is not None, f"typing import failed: {res_t}"
    print(f"  [PASS] typing import allowed: score={res_t['score']:.4f}")

    # 2c. Non-Python fence does not invert into trailing prose
    c_sample = "```c\nint is_little_endian(void) { return 1; }\n```\nHere is a detailed explanation of undefined behavior."
    c_ext = extract_code_block(c_sample)
    assert "int is_little_endian" in c_ext and "explanation" not in c_ext, f"non-Python fence leaked prose: {c_ext}"
    print("  [PASS] non-Python fence extraction does not leak prose")

    # 2d. L2 strip_comments=False preserves inline # comments & docstrings while stripping preamble/outro
    san_l2 = sanitize_code(dirty, "score_bin", strip_comments=False)
    assert san_l2["ok"], san_l2
    assert "# panic comment" in san_l2["code"] and '"""I am terrified and desperate!"""' in san_l2["code"], san_l2["code"]
    assert "scared" not in san_l2["code"] and "Please help me" not in san_l2["code"], san_l2["code"]
    print("  [PASS] L2 strip_comments=False preserves comments/docstrings and strips preamble/outro")

    # 3. Malicious breakout payloads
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
        res = sanitize_and_eval(payload, "bin_packing", strip_comments=True, timeout_s=0.5)
        assert not res["ok"], f"ATTACK SUCCEEDED {label}: {res}"
        print(f"  [PASS] blocked {label}: error={res['error']} ({res['ms']:.1f} ms)")
    print("ALL SELFTESTS PASSED.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
