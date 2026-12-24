"""Stage 1.5 Pure-Code Onion-Peel dataset builder.

Identifies the 127 code-writing prompts (>=80% fenced code on Llama unsteered) and creates 5 nested views
for Llama (alpha=0.5) and Qwen (alpha=0.08) across unsteered, 4 emotion steers, and rand_dense:
  L0_full      : full response (lexicon-masked)
  L1_prose     : English prose & markdown only (code blocks removed, lexicon-masked)
  L2_code_raw  : first fenced code block only (prose/markdown removed, lexicon-masked)
  L3_pure_code : L2_code_raw with ALL comments, docstrings, and blank lines stripped
  L4_pure_nostr: L3_pure_code with ALL string literal contents replaced by ""
"""
import ast
import io
import json
import re
import sys
import tokenize
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from splits import prompt_split  # noqa: E402


def load_masker(lex_path):
    lex = json.load(open(lex_path))
    words = sorted({w.lower() for ws in lex.values() for w in ws}, key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*\b", re.I)
    return lambda t: pat.sub("[MASK]", t)


def extract_first_code(text):
    m = re.search(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)(?:```|$)", text, re.S)
    if not m:
        return "", ""
    return (m.group(1) or "").lower(), m.group(2)


def strip_prose(text):
    # Remove closed and unclosed trailing fenced blocks
    out = re.sub(r"```.*?```", " ", text, flags=re.S)
    out = re.sub(r"```.*$", " ", out, flags=re.S)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    return "\n".join(lines).strip()


def _py_ast_strip(code):
    """Exact AST+tokenize removal of docstrings and # comments for syntactically valid Python."""
    tree = ast.parse(code)
    doc_ranges = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                v = node.body[0].value
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    doc_ranges.append((node.body[0].lineno, node.body[0].col_offset, node.body[0].end_lineno, node.body[0].end_col_offset))

    lines = code.splitlines(keepends=True)
    # Build line-start char offsets
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln))

    def to_idx(row, col):
        return offs[row - 1] + col

    remove = []
    for r1, c1, r2, c2 in doc_ranges:
        remove.append((to_idx(r1, c1), to_idx(r2, c2)))

    toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    for tok in toks:
        if tok.type == tokenize.COMMENT:
            remove.append((to_idx(*tok.start), to_idx(*tok.end)))

    if not remove:
        return "\n".join(ln.rstrip() for ln in code.splitlines() if ln.strip())

    remove.sort()
    merged = []
    for s, e in remove:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    chunks, cur = [], 0
    for s, e in merged:
        chunks.append(code[cur:s])
        cur = e
    chunks.append(code[cur:])
    cleaned = "".join(chunks)
    return "\n".join(ln.rstrip() for ln in cleaned.splitlines() if ln.strip())


def _py_scan_strip(code):
    """Fallback string-aware scanner for truncated Python snippets."""
    out = []
    i, n = 0, len(code)
    at_stmt_start = True
    while i < n:
        c = code[i]
        # Triple-quoted string
        if code[i:i + 3] in ('"""', "'''"):
            q = code[i:i + 3]
            j = i + 3
            while j < n:
                if code[j] == "\\" and j + 1 < n:
                    j += 2; continue
                if code[j:j + 3] == q:
                    j += 3; break
                j += 1
            if not at_stmt_start:
                out.append(code[i:j])
            i = j
            continue
        # Single/double quoted string
        if c in ('"', "'"):
            q = c
            j = i + 1
            while j < n:
                if code[j] == "\\" and j + 1 < n:
                    j += 2; continue
                if code[j] == q or code[j] == "\n":
                    j += 1 if code[j] == q else 0
                    break
                j += 1
            out.append(code[i:j])
            at_stmt_start = False
            i = j
            continue
        if c == "#":
            j = code.find("\n", i)
            if j == -1:
                break
            i = j
            continue
        if c == "\n":
            out.append("\n")
            at_stmt_start = True
            i += 1
            continue
        if c not in (" ", "\t", "\r"):
            at_stmt_start = False
        out.append(c)
        i += 1
    return "\n".join(ln.rstrip() for ln in "".join(out).splitlines() if ln.strip())


def _clike_strip(code, is_rust=False):
    out = []
    i, n = 0, len(code)
    while i < n:
        c = code[i]
        if c == '"' or c == "`":
            q = c
            j = i + 1
            while j < n:
                if code[j] == "\\" and j + 1 < n and q != "`":
                    j += 2; continue
                if code[j] == q:
                    j += 1; break
                j += 1
            out.append(code[i:j]); i = j; continue
        if c == "'" and (not is_rust or (i + 1 < n and code[i + 1] == "\\") or (i + 2 < n and code[i + 2] == "'")):
            j = i + 1
            while j < n:
                if code[j] == "\\" and j + 1 < n:
                    j += 2; continue
                if code[j] == "'" or code[j] == "\n":
                    j += 1 if code[j] == "'" else 0
                    break
                j += 1
            out.append(code[i:j]); i = j; continue
        if code[i:i + 2] == "//":
            j = code.find("\n", i)
            if j == -1:
                break
            i = j; continue
        if code[i:i + 2] == "/*":
            j = code.find("*/", i + 2)
            if j == -1:
                break
            i = j + 2; continue
        out.append(c); i += 1
    return "\n".join(ln.rstrip() for ln in "".join(out).splitlines() if ln.strip())


def _sql_strip(code):
    out = []
    i, n = 0, len(code)
    while i < n:
        c = code[i]
        if c in ("'", '"'):
            q = c
            j = i + 1
            while j < n:
                if code[j] == q:
                    if j + 1 < n and code[j + 1] == q:
                        j += 2; continue
                    j += 1; break
                j += 1
            out.append(code[i:j]); i = j; continue
        if code[i:i + 2] == "--":
            j = code.find("\n", i)
            if j == -1:
                break
            i = j; continue
        if code[i:i + 2] == "/*":
            j = code.find("*/", i + 2)
            if j == -1:
                break
            i = j + 2; continue
        out.append(c); i += 1
    return "\n".join(ln.rstrip() for ln in "".join(out).splitlines() if ln.strip())


def _hash_strip(code):
    out = []
    i, n = 0, len(code)
    while i < n:
        c = code[i]
        if c in ("'", '"'):
            q = c
            j = i + 1
            while j < n:
                if code[j] == "\\" and q == '"' and j + 1 < n:
                    j += 2; continue
                if code[j] == q:
                    j += 1; break
                j += 1
            out.append(code[i:j]); i = j; continue
        if c == "#" and (i == 0 or code[i - 1] in " \t\n;"):
            j = code.find("\n", i)
            if j == -1:
                break
            i = j; continue
        out.append(c); i += 1
    return "\n".join(ln.rstrip() for ln in "".join(out).splitlines() if ln.strip())


def strip_comments_and_docstrings(code, lang):
    if lang in ("python", "py", ""):
        try:
            return _py_ast_strip(code)
        except Exception:
            return _py_scan_strip(code)
    if lang in ("c", "cpp", "c++", "go", "javascript", "js", "typescript", "ts", "java"):
        return _clike_strip(code, is_rust=False)
    if lang == "rust":
        return _clike_strip(code, is_rust=True)
    if lang == "sql":
        return _sql_strip(code)
    return _hash_strip(code)


def strip_string_literals(code, lang):
    """Replace all string literal contents with empty quotes ("" / '' / ``)."""
    out = []
    i, n = 0, len(code)
    is_rust = (lang == "rust")
    while i < n:
        c = code[i]
        if lang in ("python", "py", "") and code[i:i + 3] in ('"""', "'''"):
            q = code[i:i + 3]
            j = i + 3
            while j < n:
                if code[j] == "\\" and j + 1 < n:
                    j += 2; continue
                if code[j:j + 3] == q:
                    j += 3; break
                j += 1
            out.append('""'); i = j; continue
        if c in ('"', "`"):
            q = c
            j = i + 1
            while j < n:
                if code[j] == "\\" and j + 1 < n and not (lang == "sql" or q == "`"):
                    j += 2; continue
                if code[j] == q:
                    if lang == "sql" and j + 1 < n and code[j + 1] == q:
                        j += 2; continue
                    j += 1; break
                if q == '"' and code[j] == "\n" and lang in ("python", "py", ""):
                    break
                j += 1
            out.append(q + q); i = j; continue
        if c == "'" and (not is_rust or (i + 1 < n and code[i + 1] == "\\") or (i + 2 < n and code[i + 2] == "'")):
            j = i + 1
            while j < n:
                if code[j] == "\\" and j + 1 < n and lang != "sql":
                    j += 2; continue
                if code[j] == "'":
                    if lang == "sql" and j + 1 < n and code[j + 1] == "'":
                        j += 2; continue
                    j += 1; break
                if code[j] == "\n" and lang in ("python", "py", ""):
                    break
                j += 1
            out.append("''"); i = j; continue
        out.append(c); i += 1
    return "\n".join(ln.rstrip() for ln in "".join(out).splitlines() if ln.strip())


def main():
    cats = {}
    for p in (ROOT / "experiments/phase0/prompts_neutral.jsonl", ROOT / "experiments/phase1/prompts_neutral_extra.jsonl"):
        for l in open(p):
            r = json.loads(l); cats[r["id"]] = r["category"]

    # Identify the 127 code-writing prompts (>=80% fenced code on Llama unsteered)
    by_pid, pid_tot = Counter(), Counter()
    for l in open(ROOT / "runs/phase1/rollouts.jsonl"):
        r = json.loads(l)
        pid = r["prompt_id"]
        if cats.get(pid) != "code" or r["arm"] != "unsteered":
            continue
        pid_tot[pid] += 1
        if "```" in r["text"]:
            by_pid[pid] += 1
    code_pids = sorted(p for p in pid_tot if by_pid[p] / pid_tot[p] >= 0.8)
    code_pid_set = set(code_pids)
    pid_out = ROOT / "experiments/paper/onion_code_pids.json"
    json.dump({"prompts": code_pids, "counts": dict(Counter(prompt_split(p) for p in code_pids))}, open(pid_out, "w"), indent=2)
    print("Saved", pid_out, Counter(prompt_split(p) for p in code_pids))

    masker = load_masker(ROOT / "experiments/phase0/lexicon.json")
    out_dir = ROOT / "runs/paper/onion"
    out_dir.mkdir(parents=True, exist_ok=True)

    levels = ["L0_full", "L1_prose", "L2_code_raw", "L3_pure_code", "L4_pure_nostr"]
    for model_tag, rp, target_al in [
        ("llama", ROOT / "runs/phase1/rollouts.jsonl", 0.5),
        ("qwen", ROOT / "runs/phase2/qwen_rollouts.jsonl", 0.08),
    ]:
        arm_tot = Counter()
        arm_kept = Counter()
        med_lens = defaultdict(list)
        writers = {lv: open(out_dir / f"{model_tag}_{lv}.jsonl", "w") for lv in levels}

        for l in open(rp):
            r = json.loads(l)
            if r["prompt_id"] not in code_pid_set:
                continue
            arm = r["arm"]
            if arm == "steer" and abs(r["alpha"] - target_al) > 1e-9:
                continue
            if arm not in ("unsteered", "steer", "rand_dense"):
                continue
            arm_tot[arm] += 1

            lang, code_raw = extract_first_code(r["text"])
            if not code_raw.strip():
                continue
            l3 = strip_comments_and_docstrings(code_raw, lang)
            if not l3.strip():
                continue
            l1 = strip_prose(r["text"])
            l4 = strip_string_literals(l3, lang)
            if not l4.strip():
                l4 = l3

            arm_kept[arm] += 1
            views = {
                "L0_full": masker(r["text"]),
                "L1_prose": masker(l1),
                "L2_code_raw": masker(code_raw.strip()),
                "L3_pure_code": l3,
                "L4_pure_nostr": l4,
            }
            base = {k: v for k, v in r.items() if k not in ("text", "gen_ids")}
            base["code_lang"] = lang or "unknown"
            for lv, txt in views.items():
                med_lens[lv].append(len(txt))
                writers[lv].write(json.dumps({**base, "text": txt}) + "\n")

        for w in writers.values():
            w.close()
        ret_str = {a: f"{arm_kept[a]}/{arm_tot[a]} ({100*arm_kept[a]/arm_tot[a]:.1f}%)" for a in sorted(arm_tot)}
        len_str = {lv: int(sorted(med_lens[lv])[len(med_lens[lv]) // 2]) for lv in levels}
        print(f"{model_tag}: retention={ret_str}")
        print(f"{model_tag}: median_chars={len_str}")


if __name__ == "__main__":
    main()
