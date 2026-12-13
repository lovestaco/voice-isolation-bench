"""Diagnostic: per labelled segment type (primary / secondary / mix / noise), how much each model attenuates energy (output RMS vs input RMS, dB) on the 6 headline set-B recordings.
Primary should be ~0 dB, secondary strongly negative for a voice-isolation model. Writes results/diag_attenuation" + ("_B60" if os.environ.get("SUBSET") == "60" else "") + ".json"""
import os, json, numpy as np, soundfile as sf, collections
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
seg = json.load(open(f"{ROOT}/data/krisp_bench/segments16k.json")); sub = open(f"{ROOT}/data/krisp_bench/subset6.txt").read().split() if os.environ.get("SUBSET", "6") == "6" else sorted(pd.read_csv(f"{ROOT}/data/krisp_bench/manifest.csv")["clip"]) if "pd" in dir() else sorted(__import__("pandas").read_csv(f"{ROOT}/data/krisp_bench/manifest.csv")["clip"])
res = {}
for m in ["krisp_api_viva_tel", "arctan_eigen", "deepfilternet3", "dtln", "gtcrn", "nsnet2", "rnnoise"]:
    e = collections.defaultdict(lambda: [0.0, 0.0])
    for c in sub:
        x, sr = sf.read(f"{ROOT}/outputs/B/unprocessed/{c}.wav", dtype="float64"); y, _ = sf.read(f"{ROOT}/outputs/B/{m}/{c}.wav", dtype="float64"); n = min(len(x), len(y))
        for a, b, t in seg[c]:
            i, j = int(a * sr), min(int(b * sr), n); e[t][0] += (x[i:j] ** 2).sum(); e[t][1] += (y[i:j] ** 2).sum()
    res[m] = {t: round(10 * np.log10(v[1] / v[0]), 1) for t, v in e.items()}; print(m, res[m], flush=True)
json.dump(res, open(f"{ROOT}/results/diag_attenuation" + ("_B60" if os.environ.get("SUBSET") == "60" else "") + ".json", "w"), indent=1)
