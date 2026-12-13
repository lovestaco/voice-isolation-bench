"""Download the open models used in the benchmark (pinned URLs + SHA-256 checks). Nothing here is redistributed by this repo.
  GTCRN   (MIT)            Xiaobin-Rong/gtcrn @502ebfa  stream/onnx_models/gtcrn_simple.onnx
  DTLN    (MIT)            breizhn/DTLN @1de1f15        pretrained_model/model_{1,2}.onnx
  NSNet2  (model CC BY 4.0, code MIT)  microsoft/DNS-Challenge branch icassp2021-final, NSNet2-baseline/
  DeepFilterNet3 (MIT/Apache-2.0)  deep-filter v0.5.6 release binary (Linux x86_64 by default; see --dfn-asset)
  DNSMOS P.835 (CC BY 4.0) microsoft/DNS-Challenge DNSMOS/DNSMOS/sig_bak_ovr.onnx (quality metric, used by score2.py)
RNNoise comes from pip (pyrnnoise); faster-whisper downloads its 'small' model on first use.
usage: python scripts/fetch_models.py [--dfn-asset deep-filter-0.5.6-aarch64-apple-darwin]"""
import os, sys, stat, hashlib, argparse, urllib.request
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DNS = "https://raw.githubusercontent.com/microsoft/DNS-Challenge"
FILES = [
    ("tools/src/gtcrn/stream/onnx_models/gtcrn_simple.onnx", "https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73/stream/onnx_models/gtcrn_simple.onnx", "b4718df6228e7bdf1a8a435cf98f838636eb2fd331acabf86ba87c5192ebcb87"),
    ("tools/src/DTLN/pretrained_model/model_1.onnx", "https://raw.githubusercontent.com/breizhn/DTLN/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc/pretrained_model/model_1.onnx", "22b91cae3855e5a0620e66a917ca6c82c58db0e842c770f58d86751c5e8d4ae3"),
    ("tools/src/DTLN/pretrained_model/model_2.onnx", "https://raw.githubusercontent.com/breizhn/DTLN/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc/pretrained_model/model_2.onnx", "e20c92f9233fccf29cddf86970d0d0161a03aebccc26d6f4d5639c4d5ec2e639"),
    ("tools/src/nsnet2/nsnet2-20ms-baseline.onnx", f"{DNS}/a2c7487e12d06d709aeebe5659c21bbf6e1a47aa/NSNet2-baseline/nsnet2-20ms-baseline.onnx", "88429b6253600be840ab816f46f466811d20078142fb12bff8cafe2b27bd4ca9"),
    ("tools/src/nsnet2/featurelib.py", f"{DNS}/a2c7487e12d06d709aeebe5659c21bbf6e1a47aa/NSNet2-baseline/featurelib.py", "5e13e9cd724db43660c8220564d5c0af1f91986197fcb397736299992370eacf"),
    ("models/dnsmos_sig_bak_ovr.onnx", f"{DNS}/785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/DNSMOS/sig_bak_ovr.onnx", "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"),
]
DFN_SHA = {"deep-filter-0.5.6-x86_64-unknown-linux-musl": "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da"}
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def get(rel, url, want=None):
    dst = os.path.join(ROOT, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not (os.path.exists(dst) and (want is None or sha(dst) == want)):
        print("download", url, flush=True); urllib.request.urlretrieve(url, dst + ".part"); os.replace(dst + ".part", dst)
    if want and sha(dst) != want: sys.exit(f"SHA-256 mismatch for {rel}")
    print("ok", rel)
    return dst
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dfn-asset", default="deep-filter-0.5.6-x86_64-unknown-linux-musl"); a = ap.parse_args()
    for rel, url, want in FILES: get(rel, url, want)
    exe = get("tools/deep-filter", f"https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/{a.dfn_asset}", DFN_SHA.get(a.dfn_asset))
    os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
