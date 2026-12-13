"""Transcribe every output WAV with a fixed STT: faster-whisper 'small' (multilingual), CPU float32, beam 5, temp 0, en, no VAD,
condition_on_previous_text=False; set A (short clips) without_timestamps=True, set B (long files) with timestamps.
(int8 was tried first and gave unstable/truncated output on this CPU, so float32 is used.) Caches to outputs/<set>/<model>/_transcripts.json.
usage: python transcribe.py --set A [--models m1 m2]"""
import os, sys, json, glob, argparse
from faster_whisper import WhisperModel
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--models", nargs="*"); ap.add_argument("--threads", type=int, default=4); a = ap.parse_args()
m = WhisperModel("small", device="cpu", compute_type="float32", cpu_threads=a.threads, download_root=f"{ROOT}/models/whisper")
models = a.models or sorted(os.listdir(f"{ROOT}/outputs/{a.set}"))
for mod in models:
    d = f"{ROOT}/outputs/{a.set}/{mod}"; cache = f"{d}/_transcripts.json"
    tr = json.load(open(cache)) if os.path.exists(cache) else {}
    for f in sorted(glob.glob(f"{d}/*.wav")):
        k = os.path.basename(f)[:-4]
        if k in tr: continue
        segs, _ = m.transcribe(f, language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False, vad_filter=False, without_timestamps=(a.set == "A"))
        tr[k] = " ".join(s.text.strip() for s in segs)
        json.dump(tr, open(cache, "w"), indent=1)
    print(mod, len(tr), flush=True)
