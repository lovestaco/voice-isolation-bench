"""Diagnostic (NOT the headline): headline STT settings but vad_filter=True, subset6 of set B, to test whether Arctan's high set-B WER is Whisper looping on near-silent stretches.
Writes results/diag_vad" + ("_B60" if os.environ.get("SUBSET") == "60" else "") + ".json"""
import os, json, pandas as pd, jiwer
from faster_whisper import WhisperModel
from whisper_normalizer.english import EnglishTextNormalizer
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); norm = EnglishTextNormalizer()
man = pd.read_csv(f"{ROOT}/data/krisp_bench/manifest.csv"); sub = open(f"{ROOT}/data/krisp_bench/subset6.txt").read().split() if os.environ.get("SUBSET", "6") == "6" else sorted(pd.read_csv(f"{ROOT}/data/krisp_bench/manifest.csv")["clip"]) if "pd" in dir() else sorted(__import__("pandas").read_csv(f"{ROOT}/data/krisp_bench/manifest.csv")["clip"])
m = WhisperModel("small", device="cpu", compute_type="float32", cpu_threads=2, download_root=f"{ROOT}/models/whisper")
res = {}
for mod in ["arctan_eigen", "krisp_api_viva_tel", "unprocessed"]:
    refs, hyps, per = [], [], {}
    for c in sub:
        segs, _ = m.transcribe(f"{ROOT}/outputs/B/{mod}/{c}.wav", language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False, vad_filter=True)
        h = " ".join(s.text.strip() for s in segs); r = str(man[man["clip"] == c].iloc[0]["ref_text"])
        per[c] = round(jiwer.wer(norm(r), norm(h)), 3); refs.append(norm(r)); hyps.append(norm(h))
    res[mod] = dict(per_clip=per, pooled=round(jiwer.wer(refs, hyps), 4)); print(mod, res[mod], flush=True)
    json.dump(res, open(f"{ROOT}/results/diag_vad" + ("_B60" if os.environ.get("SUBSET") == "60" else "") + ".json", "w"), indent=1)
