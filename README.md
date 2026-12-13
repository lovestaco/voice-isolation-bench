# voice-isolation-bench

Hands-on benchmark of realtime **primary speaker isolation** ("voice focus") and noise-suppression models for voice agents: does the model keep the main speaker, remove a second voice in the room, and help the speech-to-text (STT) step?

This repo has the code behind the article
**"Primary Speaker Isolation (Voice Focus) Models for Developers, Tested Hands-On"**: (link coming soon)

Systems tested (all realtime / streaming-capable):

| System | Type | Where it runs | How you get it |
|---|---|---|---|
| Unprocessed | baseline | - | - |
| RNNoise | noise suppression | local CPU | `pip install pyrnnoise` (BSD-3-Clause) |
| NSNet2 | noise suppression | local CPU | `scripts/fetch_models.py` (model CC BY 4.0, code MIT) |
| DTLN | noise suppression | local CPU | `scripts/fetch_models.py` (MIT) |
| GTCRN | noise suppression | local CPU | `scripts/fetch_models.py` (MIT) |
| DeepFilterNet3 | noise suppression | local CPU | `scripts/fetch_models.py`, `deep-filter` v0.5.6 binary (MIT / Apache-2.0) |
| Arctan Eigen | voice isolation | local CPU SDK (key validated online) | your own Arctan account and SDK key |
| Krisp Voice Isolation API (`VIVA-tel`) | voice isolation | Krisp cloud (WebSocket) | your own Krisp developer account and API key |

Metrics: word error rate (WER) of a fixed faster-whisper `small` STT with 95% bootstrap confidence intervals, plus DNSMOS P.835 and compute cost (real-time factor, RTF, for the local models). The scripts can also measure algorithmic delay (`scripts/latency.py`), but the article doesn't compare latency: Krisp is a cloud API and the others run locally, so delay depends mostly on network and deployment.

## What's in here

```
README.md  LICENSE  requirements.txt  requirements-arctan.txt  .gitignore
scripts/
  fetch_data.py         download LibriSpeech test-clean, DEMAND, the 60 set-B recordings
  fetch_models.py       download GTCRN, DTLN, NSNet2, deep-filter, DNSMOS (pinned URLs + SHA-256)
  make_testset.py       set A, first 60 clips (t00-t09, originally drawn with seed 1234, pinned in data/set_a_t00_t09_recipe.json)
  make_testset_x10.py   extends set A to 600 clips (t10-t99, seed 20261210)
  make_testset_x20.py   extends set A to 1,200 clips (t100-t199, seed 20261211)
  prep_krisp_bench.py   set B: 32 kHz -> 16 kHz, manifest, speaker segments
  expand_b.py           how the 60 set-B recordings were picked (rewrites selection60.txt identically)
  adapters.py           one function per model
  run_models.py         run one open model over a set (1 CPU thread, resumable)
  krisp_api.py          Krisp streaming client (KRISP_API_KEY)
  arctan_api.py         Arctan SDK client (ARCTAN_SDK_KEY, separate venv)
  transcribe.py         faster-whisper small, identical settings for every model
  score2.py             DNSMOS / SI-SDR features + pooled WER with bootstrap CIs
  metrics.py dnsmos.py  helpers used by score2.py
  latency.py            measured algorithmic delay of the open models
  timing_clean.py       idle 1-thread RTF
  diag_attenuation.py diag_vad.py diag_arctan_loops.py   diagnostics mentioned in the article
  run_all.sh            the whole pipeline after the data is prepared
charts/charts.py        draws charts into charts/img/ (it also draws a delay chart that the article doesn't use)
data/set_a_t00_t09_recipe.json   pinned draw for the first 10 set-A targets (see make_testset.py)
data/krisp_bench/       selection60.txt, selection_n20.txt, subset6.txt (which recordings were used)
results/                empty; the scripts write their results here
```

This repo is code only. It ships no audio, datasets, model weights or result files: the fetch scripts download the inputs from their original sources, and running the scripts produces the results. The numbers from my run are in the article.

## Prerequisites

- Linux or macOS, x86_64 or arm64, **Python 3.11** (e.g. `uv python install 3.11`), ~3 GB free disk, no GPU needed.
- Internet access for the downloads (about 1.2 GB of data plus ~500 MB of models).
- Optional: a Krisp developer account + API key, an Arctan SDK key. Without them, the six open systems still run.

## Setup

```bash
git clone https://github.com/lovestaco/voice-isolation-bench voice-isolation-bench && cd voice-isolation-bench
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # pinned; torch is the CPU wheel from download.pytorch.org
python scripts/fetch_models.py         # macOS: add --dfn-asset <the deep-filter-0.5.6 asset for your platform>
```

Paths are relative to the repo root. To keep data elsewhere, set `VIB_ROOT=/path/to/workdir` (it must contain the same `data/`, `tools/`, `models/` layout) and `VIB_DEEP_FILTER=/path/to/deep-filter` if the binary lives somewhere else.

## Datasets

```bash
python scripts/fetch_data.py                 # all three below
python scripts/fetch_data.py --only librispeech demand    # just what set A needs
```

| Dataset | License | Used for |
|---|---|---|
| LibriSpeech test-clean (https://www.openslr.org/12) | CC BY 4.0 | set A target and competing speakers |
| DEMAND, 16 kHz, DKITCHEN / DWASHING / NFIELD / STRAFFIC / TCAR (https://zenodo.org/records/1227121) | CC BY 4.0 | set A background noise |
| Krisp-AI/VoiceIsolation-Benchmark-Dataset (https://huggingface.co/datasets/Krisp-AI/VoiceIsolation-Benchmark-Dataset) | CC BY-NC 4.0 (non-commercial) | set B: 60 real recordings (30 work, 30 call center) |

`--krisp-published` also downloads Krisp's own published VI 2.5 Default outputs for the same 60 recordings (from `Krisp-AI/VoiceIsolation-Benchmark-Dataset-Processed`); they appear as a reference row only, never as a hands-on result.

## Models

`scripts/fetch_models.py` downloads, checks and places:

| Model | Source | Goes to |
|---|---|---|
| GTCRN | github.com/Xiaobin-Rong/gtcrn @502ebfa, `stream/onnx_models/gtcrn_simple.onnx` | `tools/src/gtcrn/stream/onnx_models/` |
| DTLN | github.com/breizhn/DTLN @1de1f15, `pretrained_model/model_{1,2}.onnx` | `tools/src/DTLN/pretrained_model/` |
| NSNet2 | github.com/microsoft/DNS-Challenge, branch `icassp2021-final`, `NSNet2-baseline/` | `tools/src/nsnet2/` |
| DeepFilterNet3 | github.com/Rikorose/DeepFilterNet release v0.5.6, `deep-filter` binary | `tools/deep-filter` |
| DNSMOS P.835 | github.com/microsoft/DNS-Challenge, `DNSMOS/DNSMOS/sig_bak_ovr.onnx` | `models/` |
| RNNoise | `pyrnnoise` 0.4.6 from pip | - |
| Whisper small | downloaded by faster-whisper on first use | `models/whisper/` |

## Krisp and Arctan (your own keys)

The two commercial systems need **your own accounts and keys**, and their terms of service apply to your use (including any rules on publishing benchmark results). Keys are read from environment variables only and are never printed or written to disk by these scripts.

```bash
export KRISP_API_KEY=...       # Krisp Developers Portal -> API Keys
export ARCTAN_SDK_KEY=...      # Arctan dashboard -> SDK key
```

- Krisp: `scripts/krisp_api.py` streams 16 kHz PCM16 in 30 ms frames at real-time pace to `wss://streaming.krisp.ai/voice-isolation` (model `VIVA-tel`, suppression 100). Billing is per audio minute on your account; the full run sends about 257 minutes (168 set A + 89 set B). Use `--concurrency 2` (more concurrent sessions were rejected for my account).
- Arctan: `arctan-vi` needs numpy >= 2, which conflicts with the main pins, so it gets its own venv:

```bash
python3.11 -m venv .venv-arctan && .venv-arctan/bin/pip install -r requirements-arctan.txt
.venv-arctan/bin/python scripts/arctan_api.py --set A
```

## Step by step

Run from the repo root with the venv active. Every step is resumable: rerun it after an interruption and it skips finished clips.

```bash
# 1. set A: 1,200 synthetic clips (200 targets x 6 conditions), bit-identical to the article's clips; under a minute
python scripts/make_testset.py         # t00-t09   (60 clips)
python scripts/make_testset_x10.py     # t10-t99   (-> 600)
python scripts/make_testset_x20.py     # t100-t199 (-> 1,200)

# 2. set B: the 60 real recordings
python scripts/prep_krisp_bench.py

# 3. run the open models (1 CPU thread each; run several in parallel if you have cores)
for m in unprocessed rnnoise nsnet2 dtln gtcrn deepfilternet3; do
  RESUME=1 python scripts/run_models.py --set A --model $m
  RESUME=1 python scripts/run_models.py --set B --model $m
done

# 4. optional: commercial systems (your keys)
python scripts/krisp_api.py --set A --concurrency 2 && python scripts/krisp_api.py --set B --concurrency 2
.venv-arctan/bin/python scripts/arctan_api.py --set A && .venv-arctan/bin/python scripts/arctan_api.py --set B
python scripts/run_models.py --set B --model krisp_vi25_default_published   # only after fetch_data.py --krisp-published

# 5. transcribe every output with the same STT
python scripts/transcribe.py --set A --threads 4
python scripts/transcribe.py --set B --threads 4

# 6. score: DNSMOS / SI-SDR features, then WER tables with 95% bootstrap CIs -> results/summary_*.csv, per_clip_*.csv
python scripts/score2.py features A A60 B60 B20 B6

# 7. delay and idle RTF (run on an idle machine), then the charts -> charts/img/
python scripts/latency.py
python scripts/timing_clean.py
python charts/charts.py

# extras
SUBSET=60 python scripts/diag_attenuation.py                    # level change on primary-only vs secondary-only segments
```

`scripts/run_all.sh` chains steps 3-7 (it skips Krisp/Arctan when their keys are not set).

Restricting the models: `MODELS="unprocessed gtcrn" python scripts/score2.py ...`. Systems without transcripts are skipped.

### Quick smoke test (about 5 min after the downloads, open models only)

```bash
python scripts/fetch_data.py --only librispeech demand
python scripts/make_testset.py
for m in unprocessed gtcrn; do python scripts/run_models.py --set A --model $m --targets t00 t01; done
python scripts/transcribe.py --set A --models unprocessed gtcrn
TARGETS="t00 t01" MODELS="unprocessed gtcrn" python scripts/score2.py features A
```

With `TARGETS` set, score2 writes `results/summary_A_partial.csv` / `per_clip_A_partial.csv` (24 rows: 2 targets x 6 conditions x 2 models), so a later full run doesn't mix with it. I ran exactly these commands in a fresh venv built from `requirements.txt` on Linux x86_64: the generated set-A clips were bit-identical to the ones behind the article, and the GTCRN outputs, transcripts and scores matched my original run. Other CPUs can differ slightly in the last decimals.

## Expected runtimes

Measured on an 8-vCPU x86_64 VM without GPU:

| Step | Time |
|---|---|
| downloads (data + models) | 5-15 min, depends on your connection |
| set A generation (1,200 clips) | under a minute |
| open models, set A + B (257 min of audio), 1 thread per model | RTF 0.01-0.15: from under a minute (NSNet2) to about 40 min (DeepFilterNet3) per model |
| Krisp API | real-time pace: about 2.2 h for both sets at concurrency 2 |
| Arctan SDK | about 4 h for both sets (the SDK takes ~10 s to create a processor per clip) |
| transcription (faster-whisper small, float32, 4 threads) | RTF about 0.27: about 70 min per system for both sets, about 10 h for all 9 systems one after another (run several in parallel if you have the cores) |
| scoring (DNSMOS + SI-SDR, 3 workers) | about 1 h for all models |

## Results

Results are produced by running the scripts: `scripts/score2.py` writes `results/summary_*.csv` (WER with 95% CIs, DNSMOS, SI-SDR per model and condition) and `results/per_clip_*.csv` (every clip with its transcript), and `charts/charts.py` draws the charts from them. The numbers from my run, and what they mean, are in the article: (link coming soon)

## License

Code in this repository: MIT (see `LICENSE`). Third-party models and datasets keep their own licenses (listed above); notably the Krisp benchmark recordings are CC BY-NC 4.0. Krisp and Arctan are used under their own terms with your own accounts.
