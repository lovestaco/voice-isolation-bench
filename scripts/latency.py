"""Measure algorithmic output delay of streaming models: process clean speech WITHOUT delay compensation and find the
lag of the cross-correlation peak between input and output. Writes results/latency.json"""
import os, sys, json, numpy as np, soundfile as sf, tempfile
sys.path.insert(0, os.path.dirname(__file__))
from adapters import p_rnnoise, b_deepfilternet3, ROOT
x, _ = sf.read(f"{ROOT}/data/testset_A/clean/t00.wav", dtype="float32")
def lag(x, y):
    n = len(x); X = np.fft.rfft(x, 2*n); Y = np.fft.rfft(y, 2*n); c = np.fft.irfft(Y * np.conj(X)); c = np.concatenate([c[-n:], c[:n]])
    return int(np.argmax(c) - n)
res = {}
res["rnnoise_ms"] = lag(x, p_rnnoise(x)) / 16
tmp = tempfile.mktemp(suffix=".wav"); out = tempfile.mktemp(suffix=".wav"); sf.write(tmp, x, 16000)
b_deepfilternet3([(tmp, out)], compensate_delay=False); y, _ = sf.read(out, dtype="float32"); res["deepfilternet3_no_comp_ms"] = lag(x, y) / 16
b_deepfilternet3([(tmp, out)], compensate_delay=True); y, _ = sf.read(out, dtype="float32"); res["deepfilternet3_with_-D_ms"] = lag(x, y) / 16
from adapters import p_gtcrn, p_dtln, p_nsnet2
for n, f in [("gtcrn", p_gtcrn), ("dtln", p_dtln), ("nsnet2", p_nsnet2)]: res[n + "_ms"] = lag(x, f(x)) / 16
res["frame_notes"] = {"gtcrn": "512-sample window (32 ms), 256 hop (16 ms)", "dtln": "512-sample block (32 ms), 128 shift (8 ms)", "nsnet2": "320-sample window (20 ms), 160 hop (10 ms)"}
res["note"] = "measured at 16 kHz resolution after 16k->48k->16k resampling (resampler is zero-phase, adds no lag)"
json.dump(res, open(f"{ROOT}/results/latency.json", "w"), indent=1); print(res)
