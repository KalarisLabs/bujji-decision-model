"""Bujji pipeline graphic. Run from bujji-bench/: python3 src/make_pipeline_chart.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLBACKEND", "Agg")
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import make_launch_charts as m
plt, SANS, MONO = m.plt, m.SANS, m.MONO

W, H = 12, 5.2
fig = m.canvas(W, H, "One forward pass, one calibrated decision", "how Bujji sits in an application  ·  no text is generated")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); ax.patch.set_alpha(0)

def box(x, y, w, h, fc, ec, title, lines, tcol=m.INK, lcol=m.SUB, tfs=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
    ax.text(x + 0.25, y + h - 0.3, title, fontsize=tfs, fontfamily=SANS, fontweight=700, color=tcol, va="top")
    for i, l in enumerate(lines):
        ax.text(x + 0.25, y + h - 0.78 - i * 0.34, l, fontsize=8.6, fontfamily=m.MONO, color=lcol, va="top")

def arrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=m.GREY_REF))

y0, h = 0.75, 2.9
box(0.5, y0, 2.9, h, "#ffffff", m.LINE, "Input", ["context", "question", "a list of options", "", "your prompt format"])
arrow(3.5, 4.1, y0 + h / 2)
box(4.2, y0, 3.2, h, m.BLUE, m.BLUE, "Bujji", ["26B MoE, 3.8B active", "single forward pass", "22 ms median (FP8)", "", "reads next-token logits"], tcol="#ffffff", lcol=("#d9d9de" if m.MONO_MODE else "#e6ecff"))
arrow(7.5, 8.1, y0 + h / 2)
box(8.2, y0, 3.3, h, "#ffffff", m.LINE, "Calibrated output", [])
for i, (opt, p, c) in enumerate([("[1]", 0.91, m.BLUE), ("[2]", 0.07, m.BLUE2), ("[3]", 0.02, m.BLUE3)]):
    yy = y0 + h - 1.0 - i * 0.45
    ax.text(8.45, yy, opt, fontsize=9, fontfamily=MONO, color=m.INK, va="center")
    ax.add_patch(FancyBboxPatch((8.95, yy - 0.12), 2.0 * p, 0.24, boxstyle="round,pad=0,rounding_size=0.05", fc=c, ec="none"))
    ax.text(8.95 + 2.0 * p + 0.1, yy, f"{p:.2f}", fontsize=8.6, fontfamily=MONO, color=m.SUB, va="center")
ax.text(8.45, y0 + 0.62, "top probability at or above threshold: act", fontsize=8.2, fontfamily=MONO, color=m.INK, va="center")
ax.text(8.45, y0 + 0.3, "below threshold: escalate", fontsize=8.2, fontfamily=MONO, color=m.SUB, va="center")
ax.text(0.5, 0.45, "Illustrative probabilities. The default escalation threshold is 0.72, and 0.85 for security-critical decisions.", fontsize=7.4, fontfamily=MONO, color=m.SUB)
fig.savefig(os.path.join(m.OUT, "launch_bujji_pipeline.png"), facecolor=m.BG)
print("ok")
