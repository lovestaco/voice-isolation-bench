"""Download the public datasets into data/ (nothing is redistributed by this repo):
  LibriSpeech test-clean (CC BY 4.0)      https://www.openslr.org/12            -> data/raw/LibriSpeech/
  DEMAND 16 kHz, 5 environments (CC BY 4.0, Zenodo record 1227121)           -> data/raw/<ENV>/ch01.wav ...
  Krisp-AI/VoiceIsolation-Benchmark-Dataset (CC BY-NC 4.0), metadata + the 60 recordings in data/krisp_bench/selection60.txt
                                                                              -> data/krisp_bench/raw_meta_*.jsonl, raw/<scenario>/<id>.wav
  --krisp-published also fetches Krisp's own published VI 2.5 Default outputs for those 60 (reference row only).
usage: python scripts/fetch_data.py [--only librispeech demand krisp] [--krisp-published]"""
import os, sys, tarfile, zipfile, argparse, urllib.request
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = f"{ROOT}/data/raw"; KB = f"{ROOT}/data/krisp_bench"
HF = "https://huggingface.co/datasets/Krisp-AI"
DEMAND = ["DKITCHEN", "DWASHING", "NFIELD", "STRAFFIC", "TCAR"]
def dl(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0: return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True); print("download", url, flush=True)
    urllib.request.urlretrieve(url, dst + ".part"); os.replace(dst + ".part", dst); return dst
def librispeech():
    if os.path.isdir(f"{RAW}/LibriSpeech/test-clean"): print("ok LibriSpeech test-clean"); return
    t = dl("https://www.openslr.org/resources/12/test-clean.tar.gz", f"{RAW}/test-clean.tar.gz")
    with tarfile.open(t) as tf: tf.extractall(RAW)          # creates data/raw/LibriSpeech/{test-clean,SPEAKERS.TXT,...}
    os.remove(t); print("ok LibriSpeech test-clean")
def demand():
    for env in DEMAND:
        if os.path.exists(f"{RAW}/{env}/ch01.wav"): print("ok DEMAND", env); continue
        z = dl(f"https://zenodo.org/records/1227121/files/{env}_16k.zip?download=1", f"{RAW}/{env}_16k.zip")
        with zipfile.ZipFile(z) as zf: zf.extractall(RAW)    # creates data/raw/<ENV>/ch01.wav ... ch16.wav
        os.remove(z); print("ok DEMAND", env)
def krisp(published=False):
    for sc in ["work", "call_center"]:
        dl(f"{HF}/VoiceIsolation-Benchmark-Dataset/resolve/main/{sc}/metadata.jsonl", f"{KB}/raw_meta_{sc}.jsonl")
    for p in open(f"{KB}/selection60.txt").read().split():
        dl(f"{HF}/VoiceIsolation-Benchmark-Dataset/resolve/main/{p}", f"{KB}/raw/{p}")
        if published:
            sc, f = p.split("/"); dl(f"{HF}/VoiceIsolation-Benchmark-Dataset-Processed/resolve/main/{sc}/vi_2_5_default/{f}", f"{KB}/krisp_vi25_default/{sc}/{f}")
    print("ok Krisp benchmark: 60 recordings")
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*", default=["librispeech", "demand", "krisp"]); ap.add_argument("--krisp-published", action="store_true"); a = ap.parse_args()
    if "librispeech" in a.only: librispeech()
    if "demand" in a.only: demand()
    if "krisp" in a.only: krisp(a.krisp_published)
