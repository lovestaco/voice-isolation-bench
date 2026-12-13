"""Arctan Eigen voice isolation (pip package `arctan-vi` 0.8.1, local CPU SDK; the license key is validated online by the SDK).
Docs: https://pypi.org/project/arctan-vi/ , https://www.arctan.ai/eigen/docs . Streaming usage: one Processor per stream, frames of
`config.num_frames` (= 160 samples = 10 ms at 16 kHz, the model's optimal rate), float32 [-1,1], shape (channels, frames).
The key is read ONLY from env ARCTAN_SDK_KEY (Arctan's documented variable) and passed as license_key=; it is never printed, logged or written to disk.
Only benchmark clips (public datasets) are processed. Resumable.
usage: python arctan_api.py --set A|B [--cliplist file] [--limit N]"""
import os, sys, json, time, glob, argparse, resource
import numpy as np, soundfile as sf
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SR = 16000
ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--cliplist"); ap.add_argument("--limit", type=int); a = ap.parse_args()
import arctan
key = os.environ.get("ARCTAN_SDK_KEY"); assert key, "ARCTAN_SDK_KEY not set"
indir = {"A": f"{ROOT}/data/testset_A/wav", "B": f"{ROOT}/data/krisp_bench/in16k"}[a.set]
outdir = f"{ROOT}/outputs/{a.set}/arctan_eigen"; os.makedirs(outdir, exist_ok=True)
files = sorted(glob.glob(f"{indir}/*.wav"))
if a.cliplist: keep = set(open(a.cliplist).read().split()); files = [f for f in files if os.path.basename(f)[:-4] in keep]
files = [f for f in files if not os.path.exists(f"{outdir}/{os.path.basename(f)}")]
if a.limit: files = files[:a.limit]
print(f"{len(files)} clips, {sum(sf.info(f).duration for f in files)/60:.1f} min audio", flush=True)
def cpu(): r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_utime + r.ru_stime
try:
    for attempt in range(5):  # the SDK contacts Arctan's service; one transient "service response is unavailable" was seen
        try: model = arctan.Model(license_key=key); break
        except arctan.ArtifactError as e:
            print("retry model load:", str(e).replace(key, "***")[:120], flush=True); time.sleep(10)
    else: raise SystemExit("could not load model")
    for f in files:
        if os.path.exists(f"{outdir}/{os.path.basename(f)}"): continue
        try: os.close(os.open(f"{outdir}/.lock_{os.path.basename(f)}", os.O_CREAT | os.O_EXCL))  # another worker owns this clip
        except FileExistsError: continue
        x, sr = sf.read(f, dtype="float32"); assert sr == SR
        cfg = arctan.ProcessorConfig(sample_rate=SR, num_channels=1)
        proc = arctan.Processor(model=model, config=cfg); N = cfg.num_frames  # native block, set once the processor exists
        n = int(np.ceil(len(x) / N)); xp = np.pad(x, (0, n * N - len(x))); out = np.empty_like(xp); fr = []
        t0, c0 = time.perf_counter(), cpu()
        for i in range(n):  # frame-by-frame, as a live stream
            t = time.perf_counter(); out[i*N:(i+1)*N] = proc.process(xp[None, i*N:(i+1)*N])[0]; fr.append((time.perf_counter() - t) * 1000)
        wall, cc = time.perf_counter() - t0, cpu() - c0; proc.close()
        sf.write(f"{outdir}/{os.path.basename(f)}", np.clip(out[:len(x)], -1, 1), SR)
        open(f"{outdir}/_times.jsonl", "a").write(json.dumps(dict(clip=os.path.basename(f), audio_s=len(x)/SR, wall_s=wall, cpu_s=cc, frame=N, frame_ms=N/SR*1000,
            per_frame_ms_median=float(np.median(fr)), per_frame_ms_p95=float(np.percentile(fr, 95)), per_frame_ms_max=float(max(fr)))) + "\n")
        os.remove(f"{outdir}/.lock_{os.path.basename(f)}"); print("done", os.path.basename(f), round(wall/(len(x)/SR), 3), flush=True)
    model.close()
except arctan.ArctanError as e:
    print("ARCTAN ERROR", type(e).__name__, str(e).replace(key, "***")[:400]); sys.exit(2)
