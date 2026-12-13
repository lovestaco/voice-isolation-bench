"""Build synthetic test set A from LibriSpeech test-clean (CC BY 4.0) + DEMAND (CC BY 4.0, Zenodo record 1227121).
Conditions: clean, talker_0db, talker_5db, talker_10db, noise_5db, talker5_noise10.
The 10 targets (t00-t09) and their interferers/offsets come from data/set_a_t00_t09_recipe.json (see the comment below); make_testset_x10/x20.py add the rest.
"""
import glob, os, csv, json, numpy as np, soundfile as sf
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LS = f"{ROOT}/data/raw/LibriSpeech/test-clean"
OUT = f"{ROOT}/data/testset_A"; os.makedirs(f"{OUT}/wav", exist_ok=True); os.makedirs(f"{OUT}/clean", exist_ok=True)
SR = 16000
# gender map
gender = {}
for line in open(f"{ROOT}/data/raw/LibriSpeech/SPEAKERS.TXT"):
    if line.startswith(";"): continue
    p = [x.strip() for x in line.split("|")]
    gender[p[0]] = p[1]
utts = []
for tf in glob.glob(f"{LS}/*/*/*.trans.txt"):
    d = os.path.dirname(tf)
    for line in open(tf):
        uid, txt = line.strip().split(" ", 1)
        utts.append((uid, f"{d}/{uid}.flac", txt))
info = {}
for uid, p, t in utts:
    info[uid] = sf.info(p).duration
# The original draw (seed 1234) walked glob.glob() in filesystem order, which is not portable, so the drawn targets,
# interferers and offsets are pinned in data/set_a_t00_t09_recipe.json and used here (bit-identical to the article's clips).
PIN = json.load(open(f"{ROOT}/data/set_a_t00_t09_recipe.json"))["clips"]
byid = {u[0]: u for u in utts}
targets = [byid[PIN[f"t{i:02d}"]["target_utt"]] for i in range(10)]
def load(p):
    x, sr = sf.read(p, dtype="float32"); assert sr == SR; return x
def rms(x): return np.sqrt(np.mean(x**2) + 1e-12)
noise_files = sorted(glob.glob(f"{ROOT}/data/raw/*/ch01.wav"))
rows = []
for i, (uid, p, txt) in enumerate(targets):
    s = load(p); s = s / (np.max(np.abs(s)) + 1e-9) * 0.5
    L = len(s)
    tspk = uid.split("-")[0]
    # interferer: different speaker, prefer opposite gender every other clip, long enough
    want_g = ("F" if gender[tspk] == "M" else "M") if i % 2 == 0 else gender[tspk]
    pin = PIN[f"t{i:02d}"]; iu = byid[pin["interferer_utt"]]; itf = load(iu[1])
    off = pin["interferer_offset"]; itf = itf[off:off+L]
    nf = noise_files[i % len(noise_files)]; assert os.path.relpath(nf, ROOT) == pin["noise_file"]
    nz = load(nf); off = pin["noise_offset"]; nz = nz[off:off+L]
    def scale(x, ref, db): return x * (rms(ref) / rms(x)) / (10 ** (db / 20))
    conds = {
        "clean": s,
        "talker_0db": s + scale(itf, s, 0),
        "talker_5db": s + scale(itf, s, 5),
        "talker_10db": s + scale(itf, s, 10),
        "noise_5db": s + scale(nz, s, 5),
        "talker5_noise10": s + scale(itf, s, 5) + scale(nz, s, 10),
    }
    cid = f"t{i:02d}"
    sf.write(f"{OUT}/clean/{cid}.wav", s, SR)
    for c, x in conds.items():
        peak = np.max(np.abs(x));
        g = 0.9 / peak if peak > 0.9 else 1.0
        sf.write(f"{OUT}/wav/{cid}_{c}.wav", (x * g).astype(np.float32), SR)
        rows.append(dict(clip=f"{cid}_{c}", target_id=cid, condition=c, target_utt=uid, target_gender=gender[tspk],
                         interferer_utt=iu[0] if "talker" in c else "", interferer_gender=want_g if "talker" in c else "",
                         noise_file=os.path.relpath(nf, ROOT) if "noise" in c else "", gain=g, dur_s=round(L/SR,2), ref_text=txt))
with open(f"{OUT}/manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows), "clips", sum(r['dur_s'] for r in rows)/60, "min")
