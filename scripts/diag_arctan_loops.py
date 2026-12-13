"""Diagnostic (NOT the headline): re-transcribe Arctan set-B recordings with Whisper's default temperature fallback so repetition loops are caught,
and report WER for the 6 headline recordings. Writes results/diag_arctan_fallback" + ("_B60" if os.environ.get("SUBSET") == "60" else "") + ".json"""
import os, sys, json, pandas as pd, jiwer
from faster_whisper import WhisperModel
from whisper_normalizer.english import EnglishTextNormalizer
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); norm = EnglishTextNormalizer()
man = pd.read_csv(f"{ROOT}/data/krisp_bench/manifest.csv"); print(man.columns.tolist())
sub = open(f"{ROOT}/data/krisp_bench/subset6.txt").read().split() if os.environ.get("SUBSET", "6") == "6" else sorted(pd.read_csv(f"{ROOT}/data/krisp_bench/manifest.csv")["clip"]) if "pd" in dir() else sorted(__import__("pandas").read_csv(f"{ROOT}/data/krisp_bench/manifest.csv")["clip"])
m = WhisperModel("small", device="cpu", compute_type="float32", cpu_threads=2, download_root=f"{ROOT}/models/whisper")
res = {}
for mod in ["arctan_eigen", "unprocessed"]:
    refs, hyps, per = [], [], {}
    for c in sub:
        segs, _ = m.transcribe(f"{ROOT}/outputs/B/{mod}/{c}.wav", language="en", beam_size=5, temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], condition_on_previous_text=False, vad_filter=False)
        h = " ".join(s.text.strip() for s in segs); row = man[man["clip"] == c].iloc[0]
        r = str(row["ref_text"])
        per[c] = jiwer.wer(norm(r), norm(h)); refs.append(norm(r)); hyps.append(norm(h))
    res[mod] = dict(per_clip=per, pooled=jiwer.wer(refs, hyps)); print(mod, res[mod], flush=True)
json.dump(res, open(f"{ROOT}/results/diag_arctan_fallback" + ("_B60" if os.environ.get("SUBSET") == "60" else "") + ".json", "w"), indent=1)
