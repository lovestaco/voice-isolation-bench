"""Idle-box speed measurement: 1 thread, 6 set-A clips (talker_5db of targets t00-t05, ~50 s audio), model load excluded.
Run only when nothing else is running. Writes results/timing_clean.json. RTF = wall/audio; CPU = process CPU-seconds per audio second.
usage: python timing_clean.py [model ...]   (default: rnnoise deepfilternet3 gtcrn dtln nsnet2)"""
import os; os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
import sys, time, json, resource, tempfile, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(__file__))
try:
    import torch; torch.set_num_threads(1)
except ImportError: pass
from adapters import ADAPTERS, ROOT, SR, b_deepfilternet3
clips = [f"{ROOT}/data/testset_A/wav/t0{i}_talker_5db.wav" for i in range(6)]
xs = [sf.read(c, dtype="float32")[0] for c in clips]; dur = sum(len(x) for x in xs) / SR
def cpu(): r = resource.getrusage(resource.RUSAGE_SELF); c = resource.getrusage(resource.RUSAGE_CHILDREN); return r.ru_utime + r.ru_stime + c.ru_utime + c.ru_stime
out = f"{ROOT}/results/timing_clean.json"
res = json.load(open(out)) if os.path.exists(out) else {}
res.update(audio_s=dur, threads=1)
for name in sys.argv[1:] or ["rnnoise", "deepfilternet3", "gtcrn", "dtln", "nsnet2"]:
    if name == "deepfilternet3":
        f = lambda: b_deepfilternet3([(c, tempfile.mktemp(suffix=".wav")) for c in clips])
    else:
        fn = ADAPTERS[name]["fn"]; fn(xs[0][:SR]); f = lambda: [fn(v) for v in xs]   # warm-up excluded
    t, c = time.perf_counter(), cpu(); f(); w, cc = time.perf_counter() - t, cpu() - c
    res[name] = dict(rtf=w / dur, cpu_s_per_audio_s=cc / dur); print(name, res[name], flush=True)
json.dump(res, open(out, "w"), indent=1)
