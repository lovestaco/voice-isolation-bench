"""20x run, set A: add targets t100..t199 (100 new LibriSpeech test-clean utterances, 6-12 s, speaker-balanced) with exactly the
recipe of make_testset.py (same 6 conditions, same SNR/TTR scaling, same DEMAND ch01 noises, same peak limiting).
The 600 clips of the 10x run (t00..t99) are kept untouched; their manifest rows are copied from manifest_n600.csv. Seed 20261211 (the 10x step used 20261210)."""
import random, glob, os, csv, numpy as np, soundfile as sf
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LS = f"{ROOT}/data/raw/LibriSpeech/test-clean"; OUT = f"{ROOT}/data/testset_A"; SR = 16000
rng = random.Random(20261211)
gender = {}
for line in open(f"{ROOT}/data/raw/LibriSpeech/SPEAKERS.TXT"):
    if line.startswith(";"): continue
    p = [x.strip() for x in line.split("|")]; gender[p[0]] = p[1]
utts = []
for tf in sorted(glob.glob(f"{LS}/*/*/*.trans.txt")):
    d = os.path.dirname(tf)
    for line in open(tf):
        uid, txt = line.strip().split(" ", 1); utts.append((uid, f"{d}/{uid}.flac", txt))
info = {u[0]: sf.info(u[1]).duration for u in utts}
import shutil
if not os.path.exists(f"{OUT}/manifest_n600.csv"): shutil.copy(f"{OUT}/manifest.csv", f"{OUT}/manifest_n600.csv")  # backup of the earlier, smaller set
old = [r for r in csv.DictReader(open(f"{OUT}/manifest_n600.csv")) if int(r["target_id"][1:]) < 100]; used = {r["target_utt"] for r in old}
byspk = {}
for u in utts:
    if 6.0 <= info[u[0]] <= 12.0 and u[0] not in used: byspk.setdefault(u[0].split("-")[0], []).append(u)
spk = sorted(byspk); rng.shuffle(spk); targets = []
while len(targets) < 100:
    for s in spk:
        if byspk[s] and len(targets) < 100: targets.append(byspk[s].pop(rng.randrange(len(byspk[s]))))
def load(p):
    x, sr = sf.read(p, dtype="float32"); assert sr == SR; return x
def rms(x): return np.sqrt(np.mean(x**2) + 1e-12)
noise_files = sorted(glob.glob(f"{ROOT}/data/raw/*/ch01.wav")); noises = [load(f) for f in noise_files]
rows = list(old)
for k, (uid, p, txt) in enumerate(targets):
    i = 100 + k; s = load(p); s = s / (np.max(np.abs(s)) + 1e-9) * 0.5; L = len(s); tspk = uid.split("-")[0]
    want_g = ("F" if gender[tspk] == "M" else "M") if i % 2 == 0 else gender[tspk]
    ic = [u for u in utts if u[0].split("-")[0] != tspk and gender[u[0].split("-")[0]] == want_g and info[u[0]] * SR >= L]
    iu = rng.choice(ic); itf = load(iu[1]); off = rng.randint(0, len(itf) - L); itf = itf[off:off+L]
    nf = noise_files[i % len(noise_files)]; nz = noises[i % len(noise_files)]; off = rng.randint(0, len(nz) - L); nz = nz[off:off+L]
    def scale(x, ref, db): return x * (rms(ref) / rms(x)) / (10 ** (db / 20))
    conds = {"clean": s, "talker_0db": s + scale(itf, s, 0), "talker_5db": s + scale(itf, s, 5), "talker_10db": s + scale(itf, s, 10),
             "noise_5db": s + scale(nz, s, 5), "talker5_noise10": s + scale(itf, s, 5) + scale(nz, s, 10)}
    cid = f"t{i:02d}"; sf.write(f"{OUT}/clean/{cid}.wav", s, SR)
    for c, x in conds.items():
        peak = np.max(np.abs(x)); g = 0.9 / peak if peak > 0.9 else 1.0
        sf.write(f"{OUT}/wav/{cid}_{c}.wav", (x * g).astype(np.float32), SR)
        rows.append(dict(clip=f"{cid}_{c}", target_id=cid, condition=c, target_utt=uid, target_gender=gender[tspk],
                         interferer_utt=iu[0] if "talker" in c else "", interferer_gender=want_g if "talker" in c else "",
                         noise_file=os.path.relpath(nf, ROOT) if "noise" in c else "", gain=g, dur_s=round(L/SR, 2), ref_text=txt))
with open(f"{OUT}/manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(old[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows), "clips", round(sum(float(r['dur_s']) for r in rows)/60, 2), "min;", len({r['target_utt'].split('-')[0] for r in rows}), "target speakers")
