"""Charts for the article. Reads results/summary_A.csv and summary_B60.csv (scripts/score2.py), latency.json (scripts/latency.py) and
timing_clean.json (scripts/timing_clean.py); Arctan's RTF comes from outputs/A/arctan_eigen/_times.jsonl when present.
Output: charts/img/*.png (1600 px wide). The spectrogram figure (08) needs the set-A audio and model outputs and is skipped without them.
usage: python charts/charts.py"""
import os, json, numpy as np, pandas as pd, soundfile as sf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = os.environ.get("VIB_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img"); R = f"{ROOT}/results"
os.makedirs(IMG, exist_ok=True)
# dev.to look: system sans (Helvetica/Arial from dev.to's stack; Liberation Sans is the metric-compatible fallback), near-black text, grey UI lines, one indigo accent used only for neutral emphasis
INK, G4, G7, GA, GD, GE, BG, INDIGO = "#090909", "#404040", "#717171", "#A3A3A3", "#D4D4D4", "#E5E5E5", "#F5F5F5", "#3B49DF"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 13,
                     "text.color": INK, "axes.labelcolor": G4, "axes.edgecolor": GD, "axes.titlecolor": INK, "xtick.color": G4, "ytick.color": G4,
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "grid.color": GE, "grid.linewidth": 1, "axes.axisbelow": True, "legend.labelcolor": G4, "figure.dpi": 100, "savefig.dpi": 100})
MODELS = ["unprocessed", "rnnoise", "nsnet2", "dtln", "gtcrn", "deepfilternet3", "arctan_eigen", "krisp_api_viva_tel"]
NAME = {"unprocessed": "Unprocessed", "rnnoise": "RNNoise", "deepfilternet3": "DeepFilterNet3", "gtcrn": "GTCRN", "dtln": "DTLN", "nsnet2": "NSNet2", "arctan_eigen": "Arctan Eigen", "krisp_api_viva_tel": "Krisp API (VIVA-tel)"}
# indigo tints + black/greys; every model also has its own hatch and marker so the charts work in greyscale and for colour-blind readers.
# The indigo marks the unprocessed baseline (a neutral reference), not any vendor; Krisp is near-black like the other dark tones.
COL = {"unprocessed": INDIGO, "rnnoise": "#C3C8F6", "nsnet2": "#7F89EA", "dtln": GD, "gtcrn": GA, "deepfilternet3": G7, "arctan_eigen": G4, "krisp_api_viva_tel": INK}
HATCH = {"unprocessed": "", "rnnoise": "", "nsnet2": "//", "dtln": "..", "gtcrn": "\\\\", "deepfilternet3": "", "arctan_eigen": "xx", "krisp_api_viva_tel": ""}
HC = {m: ("white" if m in ("nsnet2", "arctan_eigen") else G4) for m in COL}
MARK = {"unprocessed": "o", "rnnoise": "s", "nsnet2": "D", "dtln": "^", "gtcrn": "v", "deepfilternet3": "P", "arctan_eigen": "X", "krisp_api_viva_tel": "o"}
def style(m): return dict(color=COL[m], hatch=HATCH[m], hatchcolor=HC[m], edgecolor="white", linewidth=0.8)
def save(fig, name):
    from PIL import Image
    from PIL import ImageDraw
    W, PAD, RAD = 1600, 44, 28   # final width; content sits on a white rounded card with dev.to's #E5E5E5 border
    fp = f"{IMG}/{name}"; fig.savefig(fp, bbox_inches="tight", pad_inches=0.15, facecolor="white"); w = Image.open(fp).size[0]
    fig.savefig(fp, bbox_inches="tight", pad_inches=0.15, facecolor="white", dpi=100 * (W - 2 * PAD) / w); im = Image.open(fp).convert("RGB")
    if im.size[0] != W - 2 * PAD: im = im.resize((W - 2 * PAD, round(im.size[1] * (W - 2 * PAD) / im.size[0])), Image.LANCZOS)
    S = 2; card = Image.new("RGBA", (W * S, (im.size[1] + 2 * PAD) * S), (0, 0, 0, 0))
    ImageDraw.Draw(card).rounded_rectangle([S, S, W * S - S - 1, card.size[1] - S - 1], radius=RAD * S, fill="white", outline=GE, width=2 * S)
    card = card.resize((W, im.size[1] + 2 * PAD), Image.LANCZOS); card.paste(im, (PAD, PAD)); card.save(fp)
    plt.close(fig); print("saved", name)
A = pd.read_csv(f"{R}/summary_A.csv"); B = pd.read_csv(f"{R}/summary_B60.csv")
def bars(df, conds, labels, title, name, ylabel="WER % (lower is better)", figsize=(16, 7)):
    fig, ax = plt.subplots(figsize=figsize); w = 0.8 / len(MODELS); x = np.arange(len(conds))
    for i, m in enumerate(MODELS):
        v = [df[(df.model == m) & (df.condition == c)].WER.values for c in conds]; v = [a[0] if len(a) else np.nan for a in v]
        lo = [df[(df.model == m) & (df.condition == c)].WER_lo.values for c in conds]; lo = [a[0] if len(a) else np.nan for a in lo]
        hi = [df[(df.model == m) & (df.condition == c)].WER_hi.values for c in conds]; hi = [a[0] if len(a) else np.nan for a in hi]
        err = np.array([np.subtract(v, lo), np.subtract(hi, v)])
        b = ax.bar(x + (i - (len(MODELS) - 1) / 2) * w, v, w * 0.92, label=NAME[m], **style(m), yerr=err, error_kw=dict(ecolor=G4, lw=1, capsize=2.5))
        for r, val, h in zip(b, v, hi):
            if not np.isnan(val): ax.text(r.get_x() + r.get_width() / 2, h + 0.8, f"{val:.0f}", ha="center", va="bottom", fontsize=9, rotation=90, color=G4)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=17, fontweight="bold"); ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.0), handleheight=1.3, handlelength=2.2); ax.grid(axis="y")
    ax.text(1.0, -0.19, "Error bars: 95% bootstrap confidence intervals (resampling utterances / recordings).", transform=ax.transAxes, ha="right", fontsize=10.5, color=G7)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.28); save(fig, name)
conds = ["clean", "noise_5db", "talker_10db", "talker_5db", "talker_0db", "talker5_noise10", "ALL"]
labels = ["clean", "noise\n5 dB", "talker\n10 dB", "talker\n5 dB", "talker\n0 dB", "talker 5 dB\n+ noise 10 dB", "all 1,200\nclips"]
bars(A, conds, labels, "Set A: word error rate by condition (n = 200 clips per condition)", "01_wer_set_a.png")
nB = B[B.model == "unprocessed"].set_index("condition").n.astype(int).to_dict()
bars(B, ["work", "call_center", "ALL"], [f"Work\n({nB['work']} recordings)", f"Call center\n({nB['call_center']} recordings)", f"All {nB['ALL']}\nrecordings"], "Set B: real recordings with a second voice in the room", "02_wer_set_b.png", figsize=(16, 6.5))
# latency / RTF
lat = json.load(open(f"{R}/latency.json")); tc = json.load(open(f"{R}/timing_clean.json"))
al = A[(A.condition == "ALL")].set_index("model").median_lag_ms.to_dict()
tj = f"{ROOT}/outputs/A/arctan_eigen/_times.jsonl"
if os.path.exists(tj): at = [json.loads(l) for l in open(tj)]; a_rtf = sum(x["wall_s"] for x in at) / sum(x["audio_s"] for x in at)
else: a_rtf = None; print("no outputs/A/arctan_eigen/_times.jsonl: Arctan left out of the RTF panel")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.35, 1]})
ms = ["nsnet2", "rnnoise", "dtln", "gtcrn", "deepfilternet3", "arctan_eigen", "krisp_api_viva_tel"]
algo_d = {"rnnoise": lat["rnnoise_ms"], "deepfilternet3": lat["deepfilternet3_no_comp_ms"], "gtcrn": 32.0, "dtln": 32.0, "nsnet2": 20.0, "arctan_eigen": al["arctan_eigen"], "krisp_api_viva_tel": al["krisp_api_viva_tel"]}
algo = [algo_d[m] for m in ms]
y = np.arange(len(ms))
for i, m in enumerate(ms): a1.barh(i, algo[i], **style(m))
for i, v in enumerate(algo): a1.text(v + 3, i, f"{v:.0f} ms", va="center", fontsize=12)
a1.text(algo[-1] + 9, len(ms) - 1, "(+ network, cloud API)", va="center", fontsize=11, color=G7)
a1.set_yticks(y); a1.set_yticklabels([NAME[m] for m in ms]); a1.invert_yaxis(); a1.set_xlabel("ms"); a1.set_title("Delay added to the audio", loc="left", fontweight="bold"); a1.set_xlim(0, 60); a1.grid(axis="x")
rtf = {m: tc[m]["rtf"] for m in ["nsnet2", "rnnoise", "dtln", "gtcrn", "deepfilternet3"]}
if a_rtf is not None: rtf["arctan_eigen"] = a_rtf
[a2.bar(i, v, **style(m)) for i, (m, v) in enumerate(rtf.items())]; a2.grid(axis="y"); a2.set_xticks(range(len(rtf))); a2.set_xticklabels([NAME[m] for m in rtf], fontsize=9.5, rotation=30, ha="right")
for i, v in enumerate(rtf.values()): a2.text(i, v + 0.004, f"{v:.2f}", ha="center")
a2.axhline(1, color=INDIGO, lw=1.2, ls="--"); a2.set_ylim(0, max(rtf.values()) * 1.4); a2.set_ylabel("real-time factor on 1 CPU thread"); a2.set_title("CPU cost (lower = cheaper; 1.0 = real time)", loc="left", fontweight="bold")
a2.text(0.98, 0.95, "Krisp API runs in Krisp's cloud:\nno CPU cost on your side", transform=a2.transAxes, ha="right", va="top", fontsize=10, color=G7)
save(fig, "03_latency_rtf.png")
# quality vs latency scatter
fig, ax = plt.subplots(figsize=(14, 7.5))
aall = A[A.condition == "ALL"].set_index("model"); ball = B[B.condition == "ALL"].set_index("model")
pts = dict(algo_d)
OFF = {"nsnet2": (-20, 26), "rnnoise": (-80, -12), "dtln": (18, -30), "gtcrn": (18, 6), "deepfilternet3": (-150, -6), "arctan_eigen": (18, -4), "krisp_api_viva_tel": (18, -10)}
for m, xv in pts.items():
    ax.scatter(xv, ball.loc[m, "WER"], s=420, color=COL[m], marker=MARK[m], edgecolor=G4 if COL[m] in (GD, "#C3C8F6") else "white", lw=1.5, zorder=3)
    ax.annotate(f"{NAME[m]}\n{ball.loc[m, 'WER']:.0f}% WER" + ("\n15 ms + network" if m == "krisp_api_viva_tel" else ""), (xv, ball.loc[m, "WER"]), textcoords="offset points", xytext=OFF[m], fontsize=12, ha="left")
ax.axhline(ball.loc["unprocessed", "WER"], color=INDIGO, ls="--", lw=1.2); ax.text(0.5, ball.loc["unprocessed", "WER"] + .3, "unprocessed baseline", ha="left", color=INDIGO)
ax.set_xlabel("algorithmic delay added, ms (Krisp is a cloud API: + network)"); ax.set_ylabel(f"WER % on real recordings (set B, {nB['ALL']} recordings)"); ax.set_ylim(max(0, ball.WER.min() - 6), ball.WER.max() + 6)
ax.set_title("Accuracy vs delay (lower-left is better)", loc="left", fontsize=17, fontweight="bold"); ax.grid(); ax.set_xlim(0, 45); save(fig, "04_quality_vs_latency.png")
# diagrams
TINT = "#EEF0FC"   # light indigo tint for the one neutral-emphasis box per diagram
def box(ax, x, y, w, h, text, fc=BG, ec=GD, fs=12, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.4)); kw.setdefault("color", INK); ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, **kw)
def arrow(ax, x1, y1, x2, y2, c=G4): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18, lw=2, color=c))
# explainer
fig, ax = plt.subplots(figsize=(16, 7.6)); ax.set_xlim(0, 16); ax.set_ylim(-0.9, 7); ax.axis("off")
ax.text(0.2, 6.6, "What each tool removes from the microphone signal", fontsize=19, fontweight="bold")
srcs = [("You (the target)", INDIGO), ("Colleague talking nearby", INK), ("Fan / keyboard / street", G7)]
rows = [("Raw mic", [1, 1, 1]), ("Noise suppression\n(RNNoise, DFN3, GTCRN,\nDTLN, NSNet2)", [1, 1, 0]), ("Voice isolation\n(Krisp, Arctan)", [1, 0, 0])]
for ci, (s, c) in enumerate(srcs): ax.text(5.2 + ci * 3.6, 5.6, s, ha="center", fontsize=12.5, color=c, fontweight="bold")
for ri, (rn, keep) in enumerate(rows):
    yy = 4.2 - ri * 1.7; ax.text(0.3, yy + .45, rn, fontsize=13.5, va="center", fontweight="bold")
    for ci, k in enumerate(keep):
        x0 = 3.7 + ci * 3.6; c = srcs[ci][1]
        ax.add_patch(FancyBboxPatch((x0, yy), 3.0, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12", fc=c if k else "white", ec=c if k else GA, lw=1.6, ls="-" if k else "--"))
        ax.text(x0 + 1.5, yy + .45, "kept" if k else "removed", ha="center", va="center", color="white" if k else G7, fontsize=13, fontweight="bold" if k else "normal")
ax.text(0.3, -0.5, "A noise suppressor does not know who the main speaker is, so a second voice looks like speech worth keeping.\nVoice isolation picks one primary speaker and removes everyone else, which is what a voice agent's STT needs.", fontsize=12.5, color=G4)
save(fig, "05_noise_vs_isolation.png")
# pipeline
fig, ax = plt.subplots(figsize=(16, 6)); ax.set_xlim(0, 16); ax.set_ylim(0, 6); ax.axis("off")
st = [("Mic\n(you + colleague\n+ fan)", "white"), ("Voice isolation\n(optional layer)", TINT), ("STT\n(Whisper etc.)", BG), ("LLM", BG), ("TTS", BG)]
for i, (t, fc) in enumerate(st):
    box(ax, 0.4 + i * 3.1, 2.6, 2.4, 1.6, t, fc=fc, ec=INDIGO if fc == TINT else GD, fs=12.5)
    if i < 4: arrow(ax, 2.85 + i * 3.1, 3.4, 3.45 + i * 3.1, 3.4)
ax.text(8.0, 5.45, "Where a second voice breaks a voice agent", fontsize=19, fontweight="bold", ha="center")
ax.text(7.55, 1.9, "STT transcribes both voices\n('...and what's for lunch?')", ha="center", fontsize=12, color=INK); arrow(ax, 7.55, 2.35, 7.55, 2.58, INK)
ax.text(10.65, 1.2, "LLM answers the colleague,\nor the agent stops mid-sentence", ha="center", fontsize=12, color=INK); arrow(ax, 10.65, 1.75, 10.65, 2.58, INK)
ax.text(4.5, 1.9, "Isolate here: only the primary\nvoice reaches the STT", ha="center", fontsize=12, color=INDIGO); arrow(ax, 4.5, 2.35, 4.5, 2.58, INDIGO)
save(fig, "06_pipeline.png")
# methodology flow
fig, ax = plt.subplots(figsize=(16, 7)); ax.set_xlim(0, 16); ax.set_ylim(0, 7); ax.axis("off"); ax.text(0.2, 6.5, "How every model was tested (identical clips, identical scoring)", fontsize=19, fontweight="bold")
box(ax, 0.3, 1.3, 3.4, 2.0, "Set A: 1,200 synthetic clips\n(stress test)\nLibriSpeech + DEMAND noise\n6 conditions x 200 clips", BG, fs=11.5)
box(ax, 0.3, 4.0, 3.4, 2.0, "Set B: 60 real recordings\n(headline benchmark)\nKrisp open benchmark\n(CC BY-NC 4.0)\n30 work + 30 call center", BG, fs=11.5)
box(ax, 4.9, 2.9, 3.0, 1.9, "Each model\n(16 kHz mono in,\nstreamed in 10-30 ms\nframes where possible)", TINT, ec=INDIGO, fs=11.5)
box(ax, 9.1, 4.2, 3.0, 1.7, "faster-whisper small\nfloat32, beam 5\nsame settings for all", "white", fs=11.5)
box(ax, 9.1, 1.5, 3.0, 1.7, "SI-SDR (delay-aligned)\nDNSMOS P.835\nlatency / RTF", "white", fs=11.5)
box(ax, 13.0, 2.9, 2.8, 1.9, "WER (jiwer, Whisper\nnormaliser) per\ncondition, 95%\nbootstrap CIs", BG, fs=11.5)
for (x1, y1, x2, y2) in [(3.7, 5.0, 4.9, 4.2), (3.7, 2.4, 4.9, 3.4), (7.9, 4.1, 9.1, 5.0), (7.9, 3.6, 9.1, 2.6), (12.1, 5.0, 13.0, 4.3), (12.1, 2.4, 13.0, 3.4)]: arrow(ax, x1, y1, x2, y2)
save(fig, "07_methodology.png")
# spectrograms
import scipy.signal as ss
from matplotlib.colors import LinearSegmentedColormap
SPEC = LinearSegmentedColormap.from_list("devto", ["#FFFFFF", "#C3C8F6", INDIGO, "#1A1F66", INK])   # monotonic lightness: white -> indigo -> near-black
cl = "t00_talker_5db"; panels = [("Input: target + talker at 5 dB", f"{ROOT}/data/testset_A/wav/{cl}.wav"), ("Clean target (reference)", f"{ROOT}/data/testset_A/clean/t00.wav")] + [(NAME[m], f"{ROOT}/outputs/A/{m}/{cl}.wav") for m in ["rnnoise", "nsnet2", "dtln", "gtcrn", "deepfilternet3", "arctan_eigen", "krisp_api_viva_tel"]]
if not all(os.path.exists(p) for _, p in panels): print("skip 08_spectrograms.png (needs data/testset_A and outputs/A/*/t00_talker_5db.wav)"); raise SystemExit
fig, axs = plt.subplots(5, 2, figsize=(16, 17))
for ax, (t, p) in zip(axs.ravel(), panels):
    x, sr = sf.read(p, dtype="float32"); f, tt, S = ss.spectrogram(x, sr, nperseg=512, noverlap=384); ax.pcolormesh(tt, f / 1000, 10 * np.log10(S + 1e-10), vmin=-100, vmax=-30, cmap=SPEC, shading="auto"); ax.set_title(t, loc="left", fontweight="bold"); ax.set_ylabel("kHz")
axs.ravel()[-1].axis("off")
for ax in axs[-1]: ax.set_xlabel("seconds")
for ax in axs.ravel(): [sp.set_visible(False) for sp in ax.spines.values()]
fig.suptitle("Same talker_5db clip, before and after (spectrograms)", x=0.01, ha="left", fontsize=18, fontweight="bold"); fig.tight_layout(rect=[0, 0, 1, 0.97]); save(fig, "08_spectrograms.png")
