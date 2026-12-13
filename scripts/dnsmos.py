"""DNSMOS P.835 (SIG/BAK/OVRL), non-intrusive, CPU, following microsoft/DNS-Challenge DNSMOS/dnsmos_local.py (non-personalized)."""
import os, numpy as np, onnxruntime as ort
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s = None
def dnsmos(audio, fs=16000):
    global _s
    if _s is None:
        o = ort.SessionOptions(); o.intra_op_num_threads = 2
        _s = ort.InferenceSession(f"{ROOT}/models/dnsmos_sig_bak_ovr.onnx", o, providers=["CPUExecutionProvider"])
    L = int(9.01 * fs); audio = np.asarray(audio, dtype=np.float32)
    if np.max(np.abs(audio)) < 1e-6: return dict(SIG=np.nan, BAK=np.nan, OVRL=np.nan)
    while len(audio) < L: audio = np.append(audio, audio)
    hops = int(np.floor(len(audio) / fs) - 9.01) + 1
    p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535]); p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439]); p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    res = []
    name = _s.get_inputs()[0].name
    for i in range(hops):
        seg = audio[i * fs: i * fs + L]
        if len(seg) < L: continue
        sig, bak, ovr = _s.run(None, {name: seg[None]})[0][0]
        res.append((p_sig(sig), p_bak(bak), p_ovr(ovr)))
    r = np.mean(res, axis=0); return dict(SIG=float(r[0]), BAK=float(r[1]), OVRL=float(r[2]))
