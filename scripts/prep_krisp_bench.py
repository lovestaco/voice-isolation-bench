"""Set B: subset (seeded) of Krisp-AI/VoiceIsolation-Benchmark-Dataset (CC BY-NC 4.0), resampled 32k->16k."""
import os, json, numpy as np, soundfile as sf, csv
from scipy.signal import resample_poly
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{ROOT}/data/krisp_bench"
os.makedirs(f"{D}/in16k", exist_ok=True)
meta = {}
for sc in ["work", "call_center"]:
    for l in open(f"{D}/raw_meta_{sc}.jsonl"):
        r = json.loads(l); meta[f"{sc}/{r['file_name']}"] = r
segs, rows = {}, []
for p in open(f"{D}/" + os.environ.get("SELECTION", "selection60.txt")).read().split():
    x, sr = sf.read(f"{D}/raw/{p}", dtype="float32"); assert sr == 32000
    clip = p.replace("/", "_")[:-4]
    sf.write(f"{D}/in16k/{clip}.wav", resample_poly(x, 1, 2).astype(np.float32), 16000)
    r = meta[p]; segs[clip] = [(s["start"], s["end"], s["label"]) for s in r["segments"]]
    rows.append(dict(clip=clip, scenario=p.split("/")[0], ref_text=r["full_transcript"], dur_s=round(len(x)/sr, 1),
                     device=r.get("recording_device"), environment=r.get("environment")))
json.dump(segs, open(f"{D}/segments16k.json", "w"))
with open(f"{D}/manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), sum(r["dur_s"] for r in rows) / 60, "min")
