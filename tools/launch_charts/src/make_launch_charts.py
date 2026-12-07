"""Bujji production launch graphics (white theme). Run from bujji-bench/: python3 src/make_launch_charts.py"""
import os
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONO_MODE = os.environ.get("BUJJI_MONO") == "1"   # paper variant: no blue
OUT = os.path.join(ROOT, "paper", "figures_mono") if MONO_MODE else os.path.join(ROOT, "assets")
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(os.path.join(ROOT, "fonts")):
    fm.fontManager.addfont(os.path.join(ROOT, "fonts", f))
SANS, MONO = "Manrope", "DM Mono"

BG, INK, SUB, LINE = "#ffffff", "#0b0b0c", "#6b6b72", "#e6e6ea"
BLUE, BLUE2, BLUE3 = ("#141416", "#55565c", "#8e9097") if MONO_MODE else ("#4d7cff", "#86a3ff", "#bccdff")
OURS = "Black" if MONO_MODE else "Blue"
GREY, GREY_REF = "#cfd2d8", "#9aa0aa"
WORDMARK = Image.open(os.path.join(ROOT, "logos", "kalaris-wordmark-black.png")).convert("RGBA")


# ---------------- logos ----------------
def _disc(im, size=120, bg=(255, 255, 255, 255), ring=True):
    im = im.convert("RGBA").resize((size - 16, size - 16), Image.LANCZOS)
    base = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(base)
    d.ellipse((0, 0, size - 1, size - 1), fill=bg)
    base.alpha_composite(im, (8, 8))
    if ring:
        d.ellipse((0, 0, size - 1, size - 1), outline=(214, 216, 222, 255), width=2)
    return base


def _circle(im, size=120):
    im = im.convert("RGBA").resize((size, size), Image.LANCZOS)
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).ellipse((0, 0, size - 1, size - 1), fill=255)
    im.putalpha(m)
    return im


def _subq(size=120):
    im = Image.new("RGBA", (48, 48), (255, 255, 255, 255))
    d = ImageDraw.Draw(im)
    for x, y, c in [(0, 0, "#FFE237"), (16, 16, "#999489"), (32, 0, "#EB521E"), (0, 32, "#3F7D31"), (32, 32, "#0834BC")]:
        d.rectangle((x, y, x + 15, y + 15), fill=c)
    return _disc(im.resize((96, 96), Image.NEAREST), size)


def logo(key):
    p = os.path.join(ROOT, "logos", f"{key}.img")
    if key == "subq":
        return _subq()
    if key == "sarvamai":
        return _disc(Image.open(p))
    if key == "Kalarislabs":
        return _disc(Image.open(p), bg=(10, 10, 11, 255), ring=False)
    if key in ("Anthropic", "nace-ai", "perplexity-ai", "typesafe", "fastino", "baselabs", "cloudflare"):
        return _circle(Image.open(p))
    return _disc(Image.open(p))


# ---------------- layout helpers ----------------
def canvas(w, h, title, subtitle):
    fig = plt.figure(figsize=(w, h), dpi=200, facecolor=BG)
    fig.text(0.04, 1 - 0.45 / h, title, color=INK, fontsize=23, fontfamily=SANS, fontweight=800, va="top")
    fig.text(0.04, 1 - 1.0 / h, subtitle, color=SUB, fontsize=10, fontfamily=MONO, va="top")
    ww_in = 2.3  # wordmark width in inches
    ratio = WORDMARK.height / WORDMARK.width
    ax = fig.add_axes([1 - 0.04 - ww_in / w, 1 - (0.35 + ww_in * ratio) / h, ww_in / w, ww_in * ratio / h])
    ax.imshow(WORDMARK)
    ax.axis("off")
    return fig


def footer(fig, text):
    fig.text(0.04, 0.25 / fig.get_size_inches()[1], text, color=SUB, fontsize=7.4, fontfamily=MONO, va="bottom", linespacing=1.55)


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=SUB, length=0)
    ax.xaxis.grid(True, color=LINE, lw=0.7)
    ax.set_axisbelow(True)


def hbars(fig, rows, xmax, bottom_in, top_in, xticks, fmt, label_x=0.31, w=12, ref_line=None):
    """rows: (label, company, logo_key, value, kind) with kind in {'ours','ref','other'}"""
    H = fig.get_size_inches()[1]
    ax = fig.add_axes([label_x, bottom_in / H, 0.94 - label_x, 1 - (bottom_in + top_in) / H])
    style(ax)
    n = len(rows)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, n - 0.4)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_xticks(xticks)
    ax.set_xticklabels([fmt(t) for t in xticks], fontfamily=MONO, fontsize=8)
    pad = xmax * 0.012
    for i, (lab, comp, key, val, kind) in enumerate(rows):
        ours = kind == "ours"
        col = {"ours": BLUE, "ref": GREY_REF, "other": GREY, "vendor": GREY}[kind]
        if ours:
            col = {0: BLUE, 1: BLUE2, 2: BLUE3}[rows[:i].count(None) if False else min(sum(1 for r in rows[:i] if r[4] == "ours"), 2)]
        if kind == "vendor":
            ax.barh(i, val, height=0.62, color="#e3e6ec", edgecolor=GREY_REF, hatch="////", linewidth=0)
        else:
            ax.barh(i, val, height=0.62, color=col)
        ax.text(val + pad, i, fmt(val, True), color=INK if ours else SUB, fontsize=9.5, fontfamily=MONO,
                fontweight=500, va="center")
        ax.text(-xmax * 0.075, i - 0.13, lab, color=INK, fontsize=10.5, fontfamily=SANS,
                fontweight=800 if ours else 600, va="center", ha="right")
        ax.text(-xmax * 0.075, i + 0.25, comp, color=SUB, fontsize=7.4, fontfamily=MONO, va="center", ha="right")
        if key: ax.add_artist(AnnotationBbox(OffsetImage(logo(key), zoom=0.155), (-xmax * 0.037, i), xycoords="data",
                                     frameon=False, annotation_clip=False))
    if ref_line:
        v, t = ref_line
        ax.axvline(v, color=GREY_REF, lw=0.8, ls=(0, (2, 3)))
        ax.text(v + pad, -0.55, t, color=SUB, fontsize=7, fontfamily=MONO, va="top")
    return ax


# ---------------- data ----------------
# Artificial Analysis Decision Index v2.1 (scores as published on the site, whole numbers; page checked 2026-12-06).
AA = [
    ("d1.3-ultra", "Liquid AI", "LiquidAI", 76),
    ("Bison 31B", "Base Labs", "baselabs", 76),
    ("Drex Max v1.1", "Nace.AI", "nace-ai", 73),
    ("SubQ Snap 1.2", "Subquadratic", "subq", 73),
    ("GLiDE v1.2", "Fastino", "fastino", 73),
    ("Decider v1.3", "Perplexity", "perplexity-ai", 70),
    ("d1.2", "Liquid AI", "LiquidAI", 69),
    ("Microsoft-Decision-1.1", "Microsoft", "microsoft", 68),
    ("Elephant 9B", "Base Labs", "baselabs", 66),
    ("Jev 1.14", "TypeSafe", "typesafe", 66),
    ("Gemini Decision 1", "Google", "google", 66),
    ("Decider Flash v1.3", "Perplexity", "perplexity-ai", 64),
    ("Mercury Decide", "Inception", "inception", 62),
    ("Celeris-1.1 Decision", "Celeris", "celeris", 62),
    ("Drex 2.0", "Nace.AI", "nace-ai", 62),
    ("Clef", "Cloudflare", "cloudflare", 60),
    ("GPT-6 Luna (Decisions)", "OpenAI", "openai", 60),
    ("Clef-Omni", "Cloudflare", "cloudflare", 58),
]
BUJJI_PROXY = 85.14  # BF16 three-seed mean (results/industry_benchmark_3seed.json);
START_PROXY = 86.96  # untuned starting checkpoint, same run and items
# Bujji benchmark table card: Decision Index v2.1 proxy, FP8 and BF16 (Kalaris internal; not submitted to AA)
PRISM_RECREATION = 65.9  # Sarvam Prism, Sarvam's own recreation of the AA Decision Index (sarvam.ai/blogs/sarvam-prism, 2026-11-03)

# DecideBench v2 public leaderboard (450 items, 2026-11-18): (label, company, logo, accuracy, pair)
DB = [
    ("Claude Opus 4.8 (reference LLM)", "Anthropic", "Anthropic", 99.3, 98.7, "ref"),
    ("Drex Max", "Nace.AI", "nace-ai", 94.4, 89.3, "other"),
    ("d1.2-ultra", "Liquid AI", "LiquidAI", 92.9, 87.1, "other"),
    ("pplx-decider v1.2 27B", "Perplexity", "perplexity-ai", 92.2, 86.2, "other"),
    ("Gemini Decision 1", "Google", "google", 91.3, 83.6, "other"),
    ("Microsoft-Decision-1.1", "Microsoft", "microsoft", 91.1, 84.0, "other"),
    ("Jev 1.14", "TypeSafe", "typesafe", 88.0, 76.4, "other"),
    ("Clef 27B", "Cloudflare", "cloudflare", 85.3, 72.4, "other"),
    ("GPT-6 Luna", "OpenAI", "openai", 84.0, 72.0, "other"),
    ("Drex 2.0", "Nace.AI", "nace-ai", 80.9, 65.8, "other"),
]
# Bujji, 258-item run from the Hugging Face model cards: (label, item acc, pair acc)
BJ_DB = [("Bujji-FP8", 88.76, 79.07), ("Bujji-BF16", 86.82, 75.97), ("Bujji-NVFP4", 85.66, 72.87)]

VAR = ["Bujji-FP8", "Bujji-BF16", "Bujji-NVFP4"]
SUITES = {  # variant order: FP8, BF16, NVFP4 (model cards, n = 2,260)
    "RewardBench (200)": [92.00, 92.00, 90.50],
    "JudgeBench S1 (200)": [52.00, 53.50, 53.50],
    "DecideBench item (258)": [88.76, 86.82, 85.66],
    "DecideBench pair (129)": [79.07, 75.97, 72.87],
    "OpenDecisions (200)": [97.50, 97.50, 97.00],
    "When2Call (200)": [78.50, 76.00, 75.00],
    "Prompt injections (116)": [95.69, 96.55, 94.83],
    "CTI-Bench (150)": [74.00, 74.00, 71.33],
    "ARC-Challenge (150)": [97.33, 97.33, 96.00],
}


def pct(v, label=False):
    return f"{v:.1f}" if label else f"{v:.0f}%"


# ---------------- charts ----------------
def chart_decision_index():
    rows = [(n, c, k, v, "other") for n, c, k, v in AA]
    rows.append(("Bujji-BF16", "Kalaris Labs", "Kalarislabs", BUJJI_PROXY, "ours"))
    rows.append(("Starting checkpoint", "before Bujji training", None, START_PROXY, "ref"))
    rows.append(("Sarvam Prism", "Sarvam AI", "sarvamai", PRISM_RECREATION, "vendor"))
    rows.sort(key=lambda r: (-r[3], r[4] != "ours"))
    H = 3.2 + 0.47 * len(rows)
    fig = canvas(12, H, "Decision Index", "Decision models  ·  Artificial Analysis Decision Index v2.1 benchmark  ·  higher is better")
    hbars(fig, rows, 100, 1.65, 1.45, [0, 25, 50, 75, 100], lambda v, l=False: (f"{v:.1f}" if (v != int(v)) else f"{v:.0f}") if l else f"{v:.0f}")
    footer(fig, "Solid grey: scores published on the Artificial Analysis Decision Index v2.1 leaderboard (whole numbers).\n"
                f"{OURS} and dark grey: Kalaris Labs' own run of the v2.1 pillars, mean of three seeds over 1,886 items (Bujji-BF16 85.14,\n"
                "starting checkpoint 86.96 on the same items). Not submitted to Artificial Analysis.\n"
                f"Hatched grey: Sarvam's own recreation of the index, reported in its Prism release blog. {OURS} and hatched bars use different test sets from the leaderboard; reference only.")
    fig.savefig(os.path.join(OUT, "launch_decision_index.png"), facecolor=BG)
    plt.close(fig)


def chart_decidebench(metric, fname, title):
    idx = 3 if metric == "acc" else 4
    rows = [(r[0], r[1], r[2], r[idx], r[5]) for r in DB]
    rows += [(n, "Kalaris Labs", "Kalarislabs", (a if metric == "acc" else p), "ours") for n, a, p in BJ_DB]
    rows.sort(key=lambda r: -r[3])
    H = 3.0 + 0.5 * len(rows)
    sub = "item accuracy" if metric == "acc" else "pair accuracy (both items of a contrastive pair correct)"
    fig = canvas(12, H, f"DecideBench: {'decision accuracy' if metric == 'acc' else 'pair accuracy'}",
                 f"Bujji (all three versions) vs published decision models  ·  {sub}  ·  higher is better")
    hbars(fig, rows, 105, 1.5, 1.45, [0, 25, 50, 75, 100], lambda v, l=False: f"{v:.1f}" if l else f"{v:.0f}%",
          ref_line=(25.1, "random 25.1%"))
    footer(fig, "Other models: DecideBench v2 public leaderboard, 450 items (choyiny/decidebench, 2026-11-18). Anthropic's model is the benchmark's reference LLM.\n"
                "Bujji: Kalaris Labs' 258-item DecideBench run, a different item count than the 450-item leaderboard, so its position is indicative.")
    fig.savefig(os.path.join(OUT, fname), facecolor=BG)
    plt.close(fig)


def chart_variants():
    names = list(SUITES)
    H = 3.2 + 0.95 * len(names) * 0.62
    fig = canvas(12, H, "Bujji across three versions", "Kalaris Labs decision benchmark suites  ·  n = 2,260  ·  higher is better")
    ax = fig.add_axes([0.25, 1.5 / H, 0.69, 1 - 3.0 / H])
    style(ax)
    n = len(names)
    ax.set_xlim(0, 108)
    ax.set_ylim(-0.6, n - 0.4)
    ax.invert_yaxis()
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontfamily=SANS, fontsize=10.5, color=INK, fontweight=600)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels([f"{t}%" for t in (0, 25, 50, 75, 100)], fontfamily=MONO, fontsize=8)
    cols = [BLUE, BLUE2, BLUE3]
    bh = 0.24
    for i, nm in enumerate(names):
        for j, v in enumerate(SUITES[nm]):
            y = i + (j - 1) * (bh + 0.02)
            ax.barh(y, v, height=bh, color=cols[j])
            ax.text(v + 0.8, y, f"{v:.1f}", color=SUB, fontsize=7.2, fontfamily=MONO, va="center")
    from matplotlib.patches import Patch
    leg = ax.legend(handles=[Patch(color=c, label=v) for c, v in zip(cols, VAR)], ncol=3, frameon=False,
                    loc="lower left", bbox_to_anchor=(0, 1.0), prop={"family": SANS, "size": 9.5})
    for t in leg.get_texts():
        t.set_color(INK)
    footer(fig, "Source: Kalarislabs/Bujji, Bujji-FP8, Bujji-BF16 and Bujji-NVFP4 model cards. Kalaris Labs' own runs; not independently verified.\n"
                "Overall 12-suite accuracy: FP8 81.59%  ·  BF16 81.42%  ·  NVFP4 80.58%.")
    fig.savefig(os.path.join(OUT, "launch_bujji_versions.png"), facecolor=BG)
    plt.close(fig)


def chart_reliability():
    fig = canvas(12, 5.6, "Consistency, calibration and speed", "Bujji versions  ·  lower is better on all three panels")
    panels = [
        ("Option-order flip-rate (120 pairs)", [3.33, 5.83, 5.00], lambda v: f"{v:.2f}%"),
        ("Calibration error (ECE)", [0.0827, 0.0867, 0.0909], lambda v: f"{v:.4f}"),
        ("Median latency, vLLM on RTX PRO 6000", [22.25, 33.48, None], lambda v: f"{v:.1f} ms"),
    ]
    cols = [BLUE, BLUE2, BLUE3]
    for k, (title, vals, f) in enumerate(panels):
        ax = fig.add_axes([0.05 + k * 0.32, 0.20, 0.27, 0.46])
        style(ax)
        ax.xaxis.grid(False)
        mx = max(v for v in vals if v)
        for i, v in enumerate(vals):
            if v is None:
                ax.text(i, mx * 0.04, "not\nmeasured", color=SUB, fontsize=7.4, fontfamily=MONO, ha="center", va="bottom")
                continue
            ax.bar(i, v, color=cols[i], width=0.62)
            ax.text(i, v + mx * 0.02, f(v), color=INK, fontsize=9, fontfamily=MONO, ha="center")
        ax.set_ylim(0, mx * 1.2)
        ax.set_yticks([])
        ax.set_xticks(range(3))
        ax.set_xticklabels(VAR, fontfamily=SANS, fontsize=8.6, color=INK)
        ax.set_title(title, color=INK, fontfamily=SANS, fontweight=700, fontsize=10.5, loc="left", pad=12)
    footer(fig, "Source: Kalarislabs/Bujji hub and version model cards. Kalaris Labs' own runs; not independently verified.\n"
                "Latency is single-request p50 under vLLM (FP8 and BF16); NVFP4 latency was not measured under vLLM.")
    fig.savefig(os.path.join(OUT, "launch_bujji_reliability.png"), facecolor=BG)
    plt.close(fig)


def chart_prism():
    fig = canvas(12, 5.8, "Bujji and Sarvam Prism", "Deployment footprint and speed  ·  lower is better on both panels")
    items = [
        ("Weights on disk (GB)", [("Bujji-NVFP4", 18.0, BLUE3), ("Bujji-FP8", 29.0, BLUE), ("Bujji-BF16", 51.6, BLUE2), ("Sarvam Prism", 106.0, GREY)], lambda v: f"{v:.0f} GB"),
        ("Median request latency (ms)", [("Bujji-FP8", 22.25, BLUE), ("Bujji-BF16", 33.48, BLUE2), ("Sarvam Prism", 44.0, GREY)], lambda v: f"{v:.1f} ms"),
    ]
    for k, (title, bars, f) in enumerate(items):
        ax = fig.add_axes([0.06 + k * 0.50, 0.22, 0.40, 0.44])
        style(ax)
        ax.xaxis.grid(False)
        mx = max(b[1] for b in bars)
        for i, (nm, v, c) in enumerate(bars):
            ax.bar(i, v, color=c, width=0.62)
            ax.text(i, v + mx * 0.02, f(v), color=INK, fontsize=9, fontfamily=MONO, ha="center")
        ax.set_ylim(0, mx * 1.2)
        ax.set_yticks([])
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([b[0] for b in bars], fontfamily=SANS, fontsize=8.8, color=INK)
        ax.set_title(title, color=INK, fontfamily=SANS, fontweight=700, fontsize=10.5, loc="left", pad=12)
    footer(fig, "Bujji: Kalaris Labs measurements. Latency is single-request p50 under vLLM on one RTX PRO 6000; sizes converted from GiB.\n"
                "Sarvam Prism: figures from its Hugging Face card and release blog (about 106 GB of weights; 44 ms median on one NVIDIA B200). Different GPUs, so latency is not a like-for-like test.")
    fig.savefig(os.path.join(OUT, "launch_bujji_vs_prism.png"), facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    chart_decision_index()
    chart_decidebench("acc", "launch_decidebench_accuracy.png", "")
    chart_decidebench("pair", "launch_decidebench_pair.png", "")
    chart_variants()
    chart_reliability()
    chart_prism()
    print("ok")
