"""Krisp Voice Isolation API (official WebSocket endpoint, model VIVA-tel, 16 kHz, 30 ms frames, real-time pace).
Docs: https://developers-docs.krisp.ai/docs/realtime-voice-isolation  /  .../docs/authentication
The API key is read ONLY from the environment (KRISP_API_KEY); it is never printed, logged or written to disk.
Only benchmark clips (public datasets) are sent. Resumable. Per-clip streaming latency stats go to outputs/<set>/krisp_api_viva_tel/_times.jsonl
usage: python krisp_api.py --set A|B [--cliplist file] [--concurrency 2] [--limit N]"""
import os, sys, json, time, asyncio, argparse, glob
import numpy as np, soundfile as sf, requests, websockets
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "wss://streaming.krisp.ai/voice-isolation"; SR = 16000; FRAME = SR * 30 // 1000
MODEL = "VIVA-tel"

def session_token():
    r = requests.post("https://api.developers.krisp.ai/v2/sdk/tokens/session", json={"usage_type": "viva", "expiration_ttl": 120},
                      headers={"Authorization": "api-key " + os.environ["KRISP_API_KEY"]}, timeout=30)
    if r.status_code != 200:
        raise SystemExit(f"session token request failed: HTTP {r.status_code} {r.text[:300]}")  # server error body only, never the key
    return r.json()["data"]["session_key"]

async def process_clip(tok, x):
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    n = int(np.ceil(len(pcm) / FRAME)); pcm = np.pad(pcm, (0, n * FRAME - len(pcm)))
    sent, recv, out = [], [], []
    async with websockets.connect(URL, additional_headers={"Authorization": "api-key " + tok}, max_size=2**20, close_timeout=2) as ws:
        await ws.send(json.dumps({"model": MODEL, "sample_rate": SR, "suppression_level": 100}))
        hello = json.loads(await ws.recv())
        if hello.get("type") != "ready": raise RuntimeError(f"unexpected hello: {hello}")
        async def sender():
            t0 = time.perf_counter()
            for i in range(n):
                await asyncio.sleep(max(0, t0 + i * 0.03 - time.perf_counter()))   # real-time pace
                sent.append(time.perf_counter()); await ws.send(pcm[i*FRAME:(i+1)*FRAME].tobytes())
            await asyncio.sleep(1.5); await ws.close()
        st = asyncio.create_task(sender())
        async for m in ws:
            if isinstance(m, bytes):
                out.append(np.frombuffer(m, dtype=np.int16)); recv.append(time.perf_counter())
                if len(out) >= n: break   # every frame is back: don't wait for the close handshake
            else: raise RuntimeError(f"server message: {m[:300]}")
        st.cancel()
    y = np.concatenate(out).astype(np.float32) / 32767.0 if out else np.zeros(0, np.float32)
    k = min(len(sent), len(recv)); rtt = (np.array(recv[:k]) - np.array(sent[:k])) * 1000
    return y[:len(x)], dict(frames_sent=n, frames_recv=len(out), rtt_ms_median=float(np.median(rtt)) if k else None,
                            rtt_ms_p95=float(np.percentile(rtt, 95)) if k else None, rtt_ms_first=float(rtt[0]) if k else None)

async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--cliplist"); ap.add_argument("--concurrency", type=int, default=2); ap.add_argument("--limit", type=int); a = ap.parse_args()
    assert os.environ.get("KRISP_API_KEY"), "KRISP_API_KEY not set"
    indir = {"A": f"{ROOT}/data/testset_A/wav", "B": f"{ROOT}/data/krisp_bench/in16k"}[a.set]
    outdir = f"{ROOT}/outputs/{a.set}/krisp_api_viva_tel"; os.makedirs(outdir, exist_ok=True)
    files = sorted(glob.glob(f"{indir}/*.wav"))
    if a.cliplist: keep = set(open(a.cliplist).read().split()); files = [f for f in files if os.path.basename(f)[:-4] in keep]
    files = [f for f in files if not os.path.exists(f"{outdir}/{os.path.basename(f)}")]
    if a.limit: files = files[:a.limit]
    print(f"{len(files)} clips to process, {sum(sf.info(f).duration for f in files)/60:.1f} min audio (~{sum(sf.info(f).duration for f in files)/60/a.concurrency:.1f} min wall)", flush=True)
    tok_state = {"tok": session_token(), "t": time.time()}; sem = asyncio.Semaphore(a.concurrency); lock = asyncio.Lock()
    def tok():  # session tokens live 120 min; refresh every 60 min so long runs keep working
        if time.time() - tok_state["t"] > 3600: tok_state.update(tok=session_token(), t=time.time())
        return tok_state["tok"]
    async def one(f):
        async with sem:
            x, sr = sf.read(f, dtype="float32"); assert sr == SR
            for attempt in range(3):
                try:
                    y, st = await asyncio.wait_for(process_clip(tok(), x), len(x) / SR + 45); break
                except Exception as e:
                    print("retry", os.path.basename(f), type(e).__name__, str(e)[:200], flush=True); await asyncio.sleep(3)
            else: return
            if len(y) < len(x): y = np.pad(y, (0, len(x) - len(y)))
            sf.write(f"{outdir}/{os.path.basename(f)}", y, SR)
            async with lock:
                open(f"{outdir}/_times.jsonl", "a").write(json.dumps(dict(clip=os.path.basename(f), audio_s=len(x)/SR, **st)) + "\n")
            print("done", os.path.basename(f), st, flush=True)
    await asyncio.gather(*[one(f) for f in files])
asyncio.run(main())
