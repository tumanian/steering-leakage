"""Rebuild the L2 inputs and private key from a local steering_leakage checkout."""
import csv, hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path

out = Path(__file__).resolve().parents[1]
repo = Path(sys.argv[1]).resolve()
paper = repo/'runs/paper'
splitfile = repo/'experiments/phase1/prompt_splits.json'
lexfile = repo/'experiments/phase0/lexicon.json'
split = json.loads(splitfile.read_text())
terms = set(sum(json.loads(lexfile.read_text()).values(), []))
mask = re.compile(r'\b(?:'+'|'.join(map(re.escape, sorted(terms,key=lambda v:(-len(v),v))))+r')\w*\b', re.I)
arms = ['happy','afraid','desperation','unsteered','rand_dense']
fam = {'Llama':'llama','Qwen':'qwen06'}
files = [splitfile, lexfile]
pool = []
seen = set()
for family, tag in fam.items():
    sources = [paper/f'clean1024/{tag}_L2_1024.jsonl', paper/f'mech_followup/trackC_{tag}_klrand_L2_1024.jsonl']
    files.extend(sources)
    for source in sources:
        for line in source.read_text().splitlines():
            item = json.loads(line)
            pid, n, code = item['prompt_id'], item['sample'], item['text']
            arm = item['emotion'] if item['arm']=='steer' else item['arm']
            if split[pid]!='test' or arm not in arms:
                continue
            if (arm=='rand_dense') != (source == sources[1]):
                continue
            if n not in range(4 if arm in arms[3:] else 8):
                continue
            key = (family,pid,arm,n)
            assert key not in seen
            seen.add(key)
            if mask.search(code):
                continue
            assert code.strip() and all(x not in code for x in ('[MASK]', '<|', '<snippet>', '</snippet>', '[INST]'))
            pool.append((*key,code))
support = {(f,a):{p for g,p,b,_,_ in pool if (f,a)==(g,b)} for f in fam for a in arms}
common = set.intersection(*support.values())
eligible = [r for r in pool if r[1] in common]
texts = sorted(set(r[-1] for r in eligible))
random.Random(20261224).shuffle(texts)
idx = {v:i for i,v in enumerate(texts)}
assert len(common)==27 and len(eligible)==1641 and len(texts)==1306
with (out/'reader/inputs.jsonl').open('w') as f:
    for code in texts:
        print(json.dumps({'code':code},ensure_ascii=False),file=f)
with (out/'local/key.csv').open('w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['index','generator','prompt','condition','sample'])
    writer.writerows((idx[code],g,p,a,n) for g,p,a,n,code in sorted(eligible))
summary = dict(shared_prompt_count=len(common), unique_code=len(texts),record_count=len(eligible),
               excluded_prompt_ids=sorted(set.union(*support.values())-common),
               counts={g:dict(Counter(a for f,p,a,n,t in eligible if f==g)) for g in fam},
               inputs={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
(out/'local/manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary['counts'], summary['excluded_prompt_ids'])
