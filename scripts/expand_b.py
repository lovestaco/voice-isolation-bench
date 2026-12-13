"""Set B: how the 60 recordings were chosen. Extends the original seeded 20-recording selection (shipped as data/krisp_bench/selection_n20.txt) to 60 (adds 20 work + 20 call_center, seed 1234),
download the extra raw files from Krisp-AI/VoiceIsolation-Benchmark-Dataset (CC BY-NC 4.0, public, not gated).
Writes data/krisp_bench/selection60.txt (identical to the shipped file). Needs raw_meta_{work,call_center}.jsonl from scripts/fetch_data.py."""
import os, json, random, subprocess
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{ROOT}/data/krisp_bench"
old = open(f"{D}/selection_n20.txt").read().split(); rng = random.Random(1234); new = list(old)
for sc in ["work", "call_center"]:
    pool = sorted(f"{sc}/{json.loads(l)['file_name']}" for l in open(f"{D}/raw_meta_{sc}.jsonl"))
    pool = [p for p in pool if p not in old]; new += sorted(rng.sample(pool, 20))
open(f"{D}/selection60.txt", "w").write("\n".join(new) + "\n")
for p in new:
    dst = f"{D}/raw/{p}"
    if os.path.exists(dst) and os.path.getsize(dst) > 1000: continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"https://huggingface.co/datasets/Krisp-AI/VoiceIsolation-Benchmark-Dataset/resolve/main/{p}"
    subprocess.run(["curl", "-sfL", "--max-time", "300", "-o", dst, url], check=True); print("got", p, flush=True)
print(len(new), "recordings selected")
