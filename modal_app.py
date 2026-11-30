"""Run Phase 0 on Modal. Launch from the repo root on a machine with the `modal` CLI logged in:

    modal run modal_app.py::sweep                         # ~10-15 min: directions + layer/dose sweep
    modal run modal_app.py::phase0 --layer 16 --alphas 0.04,0.08   # ~1 h: full Phase 0 grid + readers + probes
    modal volume get steering-leakage-runs phase0 runs/   # copy results back

HF_TOKEN is read from the repo-root .env (gitignored). Results persist in the Modal volume
`steering-leakage-runs`. GPU: one L40S (48GB). Default generator Llama-3.1-8B-Instruct, cross reader Qwen2.5-7B-Instruct.
"""
import subprocess
import modal

GEN = "meta-llama/Llama-3.1-8B-Instruct"
CROSS_READER = "Qwen/Qwen2.5-7B-Instruct"
EMOTIONS = ["desperation", "calm", "afraid", "happy"]  # Phase 0 subset (Note 3)
P = "experiments/phase0"

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.4.1", "transformers==4.46.3", "accelerate==1.1.1", "numpy<2",
                      "scikit-learn==1.5.2", "tqdm")
         .add_local_dir("src", "/root/repo/src")
         .add_local_dir("experiments", "/root/repo/experiments"))
vol = modal.Volume.from_name("steering-leakage-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("steering-leakage", image=image)
kw = dict(gpu="L40S", timeout=3 * 3600, secrets=[modal.Secret.from_dotenv()],
          volumes={"/runs": vol, "/root/.cache/huggingface": hf_cache})


def sh(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run(["python", *args], check=True, cwd="/root/repo/src")
    vol.commit()


def rp(x):  # repo-relative path
    return f"/root/repo/{x}"


@app.function(**kw)
def sweep_remote(layers: list, alphas: list):
    out = "/runs/phase0"
    subprocess.run(["mkdir", "-p", out], check=True)
    sh("extract.py", "--model", GEN, "--scenarios", rp(f"{P}/scenarios.jsonl"), "--out", f"{out}/directions.pt")
    for L in layers:
        f = f"{out}/sweep_L{L}.jsonl"
        sh("generate.py", "--model", GEN, "--directions", f"{out}/directions.pt", "--layer", str(L),
           "--alphas", *map(str, alphas), "--prompts", rp(f"{P}/prompts_open.jsonl"), "--limit", "20",
           "--arms", "unsteered", "steer", "--emotions", *EMOTIONS, "--max_new", "160", "--out", f)
        sh("ppl.py", "--model", GEN, "--prompts", rp(f"{P}/prompts_open.jsonl"), "--rollouts", f,
           "--out", f.replace(".jsonl", "_ppl.jsonl"))


@app.function(**kw)
def phase0_remote(layer: int, alphas: list, dir_key: str = "directions_last", norm_key: str = "resid_norm_tok"):
    out = "/runs/phase0"
    prompts = [rp(f"{P}/prompts_neutral.jsonl"), rp(f"{P}/prompts_open.jsonl")]
    sh("generate.py", "--model", GEN, "--directions", f"{out}/directions_chat.pt", "--layer", str(layer),
       "--dir_key", dir_key, "--norm_key", norm_key,
       "--alphas", *map(str, alphas), "--prompts", *prompts, "--emotions", *EMOTIONS, "--out", f"{out}/rollouts.jsonl")
    sh("ppl.py", "--model", GEN, "--prompts", *prompts,
       "--rollouts", f"{out}/rollouts.jsonl", "--out", f"{out}/rollouts_ppl.jsonl")
    sh("ppl.py", "--ref_model", CROSS_READER, "--prompts", *prompts,  # adds ppl_ref, keeps ppl
       "--rollouts", f"{out}/rollouts_ppl.jsonl", "--out", f"{out}/rollouts_ppl.jsonl")
    for name, reader in [("same", GEN), ("cross", CROSS_READER)]:
        sh("reader_dump.py", "--reader", reader, "--rollouts", f"{out}/rollouts_ppl.jsonl",
           "--lexicon", rp(f"{P}/lexicon.json"), "--out", f"{out}/reader_{name}.npz")
        sh("probe.py", "--rollouts", f"{out}/rollouts_ppl.jsonl", "--lexicon", rp(f"{P}/lexicon.json"),
           "--reader", f"{out}/reader_{name}.npz", "--reader_ablated", f"{out}/reader_{name}_ablated.npz",
           "--out", f"{out}/probe_{name}.json")


@app.local_entrypoint()
def sweep(layers: str = "13,16,19", alphas: str = "0.02,0.04,0.08,0.12"):
    sweep_remote.remote([int(x) for x in layers.split(",")], [float(x) for x in alphas.split(",")])


@app.local_entrypoint()
def phase0(layer: int = 19, alphas: str = "0.5,0.75", dir_key: str = "directions_last", norm_key: str = "resid_norm_tok"):
    phase0_remote.remote(layer, [float(x) for x in alphas.split(",")], dir_key, norm_key)
