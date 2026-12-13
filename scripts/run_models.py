"""Run one model over a test set, single CPU thread, saving outputs + timing.
usage: python run_models.py --set A|B --model NAME"""
import os, sys, json, time, glob, argparse, resource
TH = os.environ.get("THREADS", "1"); os.environ["OMP_NUM_THREADS"] = TH; os.environ["MKL_NUM_THREADS"] = TH
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(__file__))
from adapters import ADAPTERS, ROOT, SR
ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--model", required=True); ap.add_argument("--targets", nargs="*", help="restrict set A to these target ids, e.g. t00 t05"); a = ap.parse_args()
try:
    import torch; torch.set_num_threads(int(TH))
except Exception: pass
indir = {"A": f"{ROOT}/data/testset_A/wav", "B": f"{ROOT}/data/krisp_bench/in16k"}[a.set]
outdir = f"{ROOT}/outputs/{a.set}/{a.model}"; os.makedirs(outdir, exist_ok=True)
files = sorted(glob.glob(f"{indir}/*.wav"))
if os.environ.get("CLIPLIST"):  # file with clip basenames (no .wav) to restrict the run to
    keep = set(open(os.environ["CLIPLIST"]).read().split()); files = [f for f in files if os.path.basename(f)[:-4] in keep]
SHARD = os.environ.get("SHARD")  # "i/n": process every n-th file starting at i (parallel runs)
if SHARD: i_, n_ = map(int, SHARD.split("/")); files = files[i_::n_]
RESUME = os.environ.get("RESUME") == "1"
if RESUME: files = [f for f in files if not os.path.exists(f"{outdir}/{os.path.basename(f)}")]  # timing then covers only the files processed in this invocation
if a.targets: files = [f for f in files if os.path.basename(f).split("_")[0] in a.targets]
ad = ADAPTERS[a.model]
total_audio = sum(sf.info(f).duration for f in files)
def cpu(): r = resource.getrusage(resource.RUSAGE_SELF); c = resource.getrusage(resource.RUSAGE_CHILDREN); return r.ru_utime + r.ru_stime + c.ru_utime + c.ru_stime
# warm-up (model load excluded from timing)
if "fn" in ad:
    x, _ = sf.read(files[0], dtype="float32"); ad["fn"](x[:SR])
t0, c0 = time.perf_counter(), cpu()
if "batch" in ad:
    ad["batch"]([(f, f"{outdir}/{os.path.basename(f)}") for f in files])
else:
    for f in files:
        x, sr = sf.read(f, dtype="float32"); assert sr == SR
        tf0 = time.perf_counter(); y = ad["fn"](x)
        sf.write(f"{outdir}/{os.path.basename(f)}", np.asarray(y, dtype=np.float32), SR)
        with open(f"{outdir}/_times.jsonl", "a") as tj: tj.write(json.dumps(dict(clip=os.path.basename(f), audio_s=len(x)/SR, wall_s=time.perf_counter()-tf0, threads=int(TH))) + "\n")
wall, cpus = time.perf_counter() - t0, cpu() - c0
info = dict(model=a.model, set=a.set, n_files=len(files), audio_s=total_audio, wall_s=wall, cpu_s=cpus,
            rtf=wall / total_audio, cpu_core_s_per_audio_s=cpus / total_audio, threads=int(TH))
if not (RESUME or SHARD): json.dump(info, open(f"{outdir}/_timing.json", "w"), indent=1); print(info)
