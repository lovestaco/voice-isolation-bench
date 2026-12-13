"""Model adapters. To add a model: write one function `process(x: np.ndarray[float32, 16 kHz mono]) -> np.ndarray`
(or a batch function taking [(in_wav, out_wav), ...]) and register it in ADAPTERS.
All adapters receive and must return 16 kHz mono float32."""
import os, subprocess, tempfile, shutil, numpy as np, soundfile as sf
from scipy.signal import resample_poly
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 16000

def rs(x, sr_in, sr_out):
    if sr_in == sr_out: return x.astype(np.float32)
    from math import gcd
    g = gcd(sr_in, sr_out); return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)

def fit(y, n):
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))

# ---------- unprocessed baseline ----------
def p_unprocessed(x): return x

# ---------- RNNoise (xiph, via pyrnnoise; 48 kHz, 10 ms frames, frame-by-frame streaming) ----------
_rnn = None
def p_rnnoise(x):
    from pyrnnoise import RNNoise
    x48 = rs(x, SR, 48000)
    d = RNNoise(sample_rate=48000)
    pcm = (np.clip(x48, -1, 1) * 32767).astype(np.int16)
    out = []
    # feed in 10 ms frames, as a live stream would
    for i in range(0, len(pcm), 480):
        chunk = pcm[i:i+480]
        last = i + 480 >= len(pcm)
        for _, fr in d.denoise_chunk(chunk, partial=last):
            out.append(np.atleast_2d(fr)[0])
    y = np.concatenate(out).astype(np.float32) / 32767.0
    return fit(rs(y, 48000, SR), len(x))

# ---------- DeepFilterNet3 via official Rust `deep-filter` binary (frame-by-frame streaming, 48 kHz) ----------
def b_deepfilternet3(pairs, compensate_delay=True):
    exe = os.environ.get("VIB_DEEP_FILTER") or f"{ROOT}/tools/deep-filter"  # deep-filter v0.5.6 release binary
    tmp = tempfile.mkdtemp(); tin = f"{tmp}/in"; tout = f"{tmp}/out"; os.makedirs(tin)
    lens = {}
    for i, (src, dst) in enumerate(pairs):
        x, sr = sf.read(src, dtype="float32"); lens[i] = len(x)
        sf.write(f"{tin}/{i:05d}.wav", rs(x, sr, 48000), 48000, subtype="PCM_16")
    cmd = [exe, "-o", tout] + (["-D"] if compensate_delay else []) + sorted(f"{tin}/{f}" for f in os.listdir(tin))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for i, (src, dst) in enumerate(pairs):
        y, sr = sf.read(f"{tout}/{i:05d}.wav", dtype="float32")
        sf.write(dst, fit(rs(y, sr, SR), lens[i]), SR)
    shutil.rmtree(tmp)

# ---------- shared ONNX helper (1 thread, so RTF numbers are single-thread) ----------
_ort = {}
def _sess(path):
    if path not in _ort:
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
        _ort[path] = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
    return _ort[path]

# ---------- GTCRN (Xiaobin-Rong/gtcrn, MIT). Official STREAMING ONNX (stream/onnx_models/gtcrn_simple.onnx, exported from the DNS3-trained
# checkpoint), one STFT frame (512 window / 256 hop, 16 kHz, sqrt-Hann) per call with explicit conv/TRA/GRU caches. ----------
def p_gtcrn(x):
    import torch, librosa
    s = _sess(f"{ROOT}/tools/src/gtcrn/stream/onnx_models/gtcrn_simple.onnx")
    X = torch.stft(torch.from_numpy(x), 512, 256, 512, torch.hann_window(512).pow(0.5), return_complex=False)[None].numpy()  # (1,257,T,2), as in the official demo
    conv = np.zeros([2, 1, 16, 16, 33], np.float32); tra = np.zeros([2, 3, 1, 1, 16], np.float32); inter = np.zeros([2, 1, 33, 16], np.float32)
    outs = []
    for i in range(X.shape[2]):
        o, conv, tra, inter = s.run([], {"mix": X[..., i:i+1, :], "conv_cache": conv, "tra_cache": tra, "inter_cache": inter}); outs.append(o)
    O = np.concatenate(outs, axis=2)
    y = librosa.istft(O[0, ..., 0] + 1j * O[0, ..., 1], n_fft=512, hop_length=256, win_length=512, window=np.hanning(512) ** 0.5)
    return fit(y, len(x))

# ---------- DTLN (breizhn/DTLN, MIT). Official pretrained ONNX pair (pretrained_model/model_1.onnx + model_2.onnx, trained on 500 h DNS-Challenge data);
# official real_time_processing_onnx.py loop: 512-sample block, 128-sample (8 ms) shift, LSTM states carried between blocks. ----------
def p_dtln(x):
    s1 = _sess(f"{ROOT}/tools/src/DTLN/pretrained_model/model_1.onnx"); s2 = _sess(f"{ROOT}/tools/src/DTLN/pretrained_model/model_2.onnx")
    n1 = [i.name for i in s1.get_inputs()]; n2 = [i.name for i in s2.get_inputs()]
    st1 = np.zeros([1, 2, 128, 2], np.float32); st2 = np.zeros([1, 2, 128, 2], np.float32)
    B, SH = 512, 128
    audio = np.concatenate([x, np.zeros(B, np.float32)]).astype(np.float32)  # flush tail so no samples are lost
    out = np.zeros(len(audio), np.float32); inb = np.zeros(B, np.float32); outb = np.zeros(B, np.float32)
    for idx in range((len(audio) - (B - SH)) // SH):
        inb[:-SH] = inb[SH:]; inb[-SH:] = audio[idx*SH:(idx+1)*SH]
        F = np.fft.rfft(inb); mag = np.abs(F).reshape(1, 1, -1).astype(np.float32); ph = np.angle(F)
        mask, st1 = s1.run(None, {n1[0]: mag, n1[1]: st1})
        blk = np.fft.irfft(mag * mask * np.exp(1j * ph)).reshape(1, 1, -1).astype(np.float32)
        ob, st2 = s2.run(None, {n2[0]: blk, n2[1]: st2})
        outb[:-SH] = outb[SH:]; outb[-SH:] = 0; outb += np.squeeze(ob)
        out[idx*SH:(idx+1)*SH] = outb[:SH]
    return fit(out, len(x))

# ---------- NSNet2 (microsoft/DNS-Challenge, branch icassp2021-final, NSNet2-baseline/nsnet2-20ms-baseline.onnx; model files CC BY 4.0, code MIT).
# Causal GRU, 20 ms window / 10 ms hop, log-power features, 16 kHz. The ONNX has no state I/O, so Microsoft's enhancer runs the whole sequence in one call
# (identical result to frame-by-frame for a causal net, but faster per frame than a true streaming loop would be). ----------
def p_nsnet2(x):
    import sys, scipy.signal as _sg
    if not hasattr(_sg, "blackman"): _sg.blackman = _sg.windows.blackman; _sg.blackmanharris = _sg.windows.blackmanharris  # old import in featurelib
    d = f"{ROOT}/tools/src/nsnet2"
    if d not in sys.path: sys.path.insert(0, d)
    import featurelib
    cfg = dict(winlen=0.02, hopfrac=0.5, fs=16000, mingain=-80, feattype="LogPow")
    s = _sess(f"{d}/nsnet2-20ms-baseline.onnx")
    spec = featurelib.calcSpec(x.astype(np.float64), cfg); feat = np.expand_dims(np.transpose(featurelib.calcFeat(spec, cfg)), 0).astype(np.float32)
    g = np.transpose(s.run(None, {s.get_inputs()[0].name: feat})[0][0]); g = np.clip(g, 10 ** (cfg["mingain"] / 20), 1.0)
    y = featurelib.spec2sig(spec * g, cfg)
    return fit(y, len(x))

# ---------- Krisp Voice Isolation API (own run through official WebSocket API: scripts/krisp_api.py) ----------
def p_krisp_api(x):
    raise RuntimeError("Krisp is run via scripts/krisp_api.py (WebSocket streaming, key from env KRISP_API_KEY); outputs land in outputs/<set>/krisp_api_viva_tel/")

# ---------- Krisp VI 2.5 Default: outputs PUBLISHED by Krisp in Krisp-AI/VoiceIsolation-Benchmark-Dataset-Processed
# (not run by us; only available for set B; timing not measurable) ----------
def b_krisp_published(pairs):
    for src, dst in pairs:
        clip = os.path.basename(src)[:-4]; sc, fid = clip.rsplit("_", 1)
        y, sr = sf.read(f"{ROOT}/data/krisp_bench/krisp_vi25_default/{sc}/{fid}.wav", dtype="float32")
        x = sf.info(src); sf.write(dst, fit(rs(y, sr, SR), x.frames), SR)

ADAPTERS = {
    "gtcrn":            dict(fn=p_gtcrn, kind="realtime", type="noise suppression"),
    "dtln":             dict(fn=p_dtln, kind="realtime", type="noise suppression"),
    "nsnet2":           dict(fn=p_nsnet2, kind="realtime", type="noise suppression"),
    "krisp_vi25_default_published": dict(batch=b_krisp_published, kind="realtime", type="voice isolation", published=True),
    "unprocessed":      dict(fn=p_unprocessed, kind="baseline", type="-"),
    "rnnoise":          dict(fn=p_rnnoise, kind="realtime", type="noise suppression"),
    "deepfilternet3":   dict(batch=b_deepfilternet3, kind="realtime", type="noise suppression"),
    "krisp_api_viva_tel": dict(fn=p_krisp_api, kind="realtime", type="voice isolation", external="scripts/krisp_api.py"),
}
