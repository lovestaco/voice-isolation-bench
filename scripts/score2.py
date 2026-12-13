"""Scoring. Stage 1 (cached, parallel): per-clip DNSMOS P.835 and, for set A, delay-aligned SI-SDR -> results/cache/<set>_<model>.json.
Stage 2: pooled WER (jiwer + Whisper English normalizer)
per tag and condition with 95% percentile bootstrap CIs (2000 resamples, seed 0; set A resamples target utterances so the 'ALL' row
keeps the six conditions of one utterance together; set B resamples recordings).
Tags: A (all set-A clips in the manifest, 1,200 in the article), A60 (original t00-t09 subset), B60 (all 60 real recordings), B20 (original 20), B6 (original subset6).
usage: python score2.py [features] [tags...]
env: WORKERS (feature processes, default 3); TARGETS="t00 t01" restricts set A to those target utterances (quick tests; writes *_partial.csv so the full-run files are not overwritten);
MODELS="unprocessed gtcrn" restricts the models (default: all that have transcripts)."""
import os, sys, json, glob, numpy as np, pandas as pd, soundfile as sf, jiwer
from concurrent.futures import ProcessPoolExecutor
from whisper_normalizer.english import EnglishTextNormalizer
sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); norm = EnglishTextNormalizer()
MODELS = os.environ.get("MODELS", "unprocessed rnnoise nsnet2 dtln gtcrn deepfilternet3 krisp_api_viva_tel arctan_eigen krisp_vi25_default_published").split()
KB = f"{ROOT}/data/krisp_bench"
def manifest(S):
    if S == "A": return pd.read_csv(f"{ROOT}/data/testset_A/manifest.csv")
    m = pd.read_csv(f"{KB}/manifest.csv"); m["condition"] = m["scenario"]; m["target_id"] = m["clip"]; return m
def feat_job(args):
    S, mod, clips = args
    from metrics import si_sdr, align; from dnsmos import dnsmos
    out = {}
    for clip, tid in clips:
        y, _ = sf.read(f"{ROOT}/outputs/{S}/{mod}/{clip}.wav", dtype="float32"); r = dnsmos(y)
        if S == "A":
            c, _ = sf.read(f"{ROOT}/data/testset_A/clean/{tid}.wav", dtype="float32"); ya, lag = align(y, c); r["si_sdr"] = float(si_sdr(ya, c)); r["lag_ms"] = lag / 16
        out[clip] = r
    return S, mod, out
def features(workers=3):
    os.makedirs(f"{ROOT}/results/cache", exist_ok=True); jobs = []; caches = {}
    for S in "AB":
        if not os.path.exists(f"{ROOT}/data/testset_A/manifest.csv" if S == "A" else f"{KB}/manifest.csv"): continue  # set not built yet
        man = manifest(S)
        for mod in MODELS:
            cf = f"{ROOT}/results/cache/{S}_{mod}.json"; c = json.load(open(cf)) if os.path.exists(cf) else {}
            caches[(S, mod)] = c
            todo = [(r["clip"], r["target_id"]) for _, r in man.iterrows() if not (S == "A" and os.environ.get("TARGETS")) or r["target_id"] in os.environ["TARGETS"].split()]
            todo = [(clip, tid) for clip, tid in todo if clip not in c and os.path.exists(f"{ROOT}/outputs/{S}/{mod}/{clip}.wav")]
            for i in range(0, len(todo), 25): jobs.append((S, mod, todo[i:i+25]))
    print("feature jobs", len(jobs), flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for S, mod, out in ex.map(feat_job, jobs):
            caches[(S, mod)].update(out); json.dump(caches[(S, mod)], open(f"{ROOT}/results/cache/{S}_{mod}.json", "w"))
            print(S, mod, len(caches[(S, mod)]), flush=True)
def pooled(g): return 100 * (g["sub"].sum() + g["dele"].sum() + g["ins"].sum()) / g.ref_words.sum()
def boot(g, B=2000, seed=0):
    # cluster bootstrap over target_id
    per = g.groupby("target_id")[["sub", "dele", "ins", "ref_words"]].sum(); e = (per["sub"] + per["dele"] + per["ins"]).values; n = per.ref_words.values
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(e), (B, len(e))); w = 100 * e[idx].sum(1) / n[idx].sum(1)
    return np.percentile(w, 2.5), np.percentile(w, 97.5)
def score(TAG):
    S = TAG[0]; man = manifest(S)
    if S == "A" and os.environ.get("TARGETS"): man = man[man.target_id.isin(os.environ["TARGETS"].split())]
    if TAG == "A60": man = man[man.target_id.isin([f"t{i:02d}" for i in range(10)])]
    if TAG == "B20": man = man[man["clip"].isin([p.replace("/", "_")[:-4] for p in open(f"{KB}/selection_n20.txt").read().split()])]
    if TAG == "B6": man = man[man["clip"].isin(open(f"{KB}/subset6.txt").read().split())]
    rows = []
    for mod in MODELS:
        tf = f"{ROOT}/outputs/{S}/{mod}/_transcripts.json"; cf = f"{ROOT}/results/cache/{S}_{mod}.json"
        if not os.path.exists(tf): continue
        tr = json.load(open(tf)); c = json.load(open(cf)) if os.path.exists(cf) else {}
        miss = [k for k in man["clip"] if k not in tr or k not in c]
        if miss: print(f"SKIP {mod} {TAG}: {len(miss)}/{len(man)} clips missing"); continue
        for _, r in man.iterrows():
            ref, hyp = norm(r.ref_text), norm(tr[r["clip"]]); o = jiwer.process_words(ref, hyp)
            rows.append(dict(model=mod, clip=r["clip"], target_id=r.target_id, condition=r.condition, ref_words=len(ref.split()), sub=o.substitutions, dele=o.deletions, ins=o.insertions, hyp=tr[r["clip"]], **c[r["clip"]]))
    df = pd.DataFrame(rows); SFX = "_partial" if os.environ.get("TARGETS") else ""; df.to_csv(f"{ROOT}/results/per_clip_{TAG}{SFX}.csv", index=False); out = []
    for (mod, cond), g in list(df.groupby(["model", "condition"])) + [((m, "ALL"), g) for m, g in df.groupby("model")]:
        lo, hi = boot(g); n = g.ref_words.sum()
        d = dict(model=mod, condition=cond, WER=pooled(g), WER_lo=lo, WER_hi=hi, ins_pct=100 * g.ins.sum() / n, del_pct=100 * g.dele.sum() / n,
                 OVRL=g.OVRL.mean(), SIG=g.SIG.mean(), BAK=g.BAK.mean(), n=len(g), n_words=n)
        if S == "A": d.update(SI_SDR=g.si_sdr.mean(), median_lag_ms=g.lag_ms.median())
        t = f"{ROOT}/outputs/{S}/{mod}/_timing.json"
        if os.path.exists(t): j = json.load(open(t)); d.update(RTF_1thread=j["rtf"], cpu_core_s_per_audio_s=j["cpu_core_s_per_audio_s"])
        out.append(d)
    summ = pd.DataFrame(out); summ.round(3).to_csv(f"{ROOT}/results/summary_{TAG}{SFX}.csv", index=False)
    print(TAG); print(summ[summ.condition.isin(["ALL", "talker_5db", "talker_0db", "work", "call_center"])][["model", "condition", "WER", "WER_lo", "WER_hi", "n"]].round(1).to_string(index=False))
if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "features": features(int(os.environ.get("WORKERS", 3))); a = a[1:]
    for t in a: score(t)
