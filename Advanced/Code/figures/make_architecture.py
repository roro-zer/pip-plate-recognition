"""Draws the CS-AttnNet architecture diagram used in the report (fig/architecture.pdf)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out = sys.argv[1] if len(sys.argv) > 1 else "architecture.pdf"
fig, ax = plt.subplots(figsize=(14, 3.6))
ax.set_xlim(0, 14); ax.set_ylim(0, 3.6); ax.axis("off")
CA, CB, CF, CH = "#f6c9a8", "#b9d3ee", "#d5c4ea", "#c9e8c4"

def box(x, y, w, h, text, c, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=c, ec="#333", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

def arrow(x0, y0, x1, y1, txt=None, c="#333"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=c))
    if txt:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, txt, ha="center", fontsize=7.5, color=c)

box(0.1, 1.35, 1.3, 0.9, "Plate (RGB)\nwhite balance\n+ plate mask", "#eeeeee")
box(1.9, 2.3, 2.0, 1.0, "Stream A input\n$(\\Delta a^*, \\Delta b^*, \\Delta H)$\n$L^*$ discarded", CA)
box(1.9, 0.3, 2.0, 1.0, "Stream B input\nedge density $\\times 3$\nHough density / $\\bar r$ / $\\sigma_r$", CB)
arrow(1.4, 1.95, 1.9, 2.8); arrow(1.4, 1.65, 1.9, 0.8)
box(4.3, 2.3, 1.6, 1.0, "Residual CNN\nstride 16\n$\\rightarrow T_A$", CA)
box(4.3, 0.3, 1.6, 1.0, "Residual CNN\nstride 16\n$\\rightarrow T_B$", CB)
arrow(3.9, 2.8, 4.3, 2.8); arrow(3.9, 0.8, 4.3, 0.8)
box(6.25, 2.45, 1.1, 0.7, "conf. map\n$c_A$", CA, 8)
box(6.25, 0.45, 1.1, 0.7, "reliab. map\n$s_B$", CB, 8)
arrow(5.9, 2.8, 6.25, 2.8); arrow(5.9, 0.8, 6.25, 0.8)
box(7.8, 0.3, 2.6, 3.0, "", CF)
ax.text(9.1, 3.05, "Guided cross-attention fusion $\\times 2$", ha="center", fontsize=8.5, weight="bold")
box(8.0, 2.0, 2.2, 0.75, "A$\\rightarrow$B: $Q{=}T_A$, $K,V{=}T_B$\n$+\\beta\\log c_A - d^2/2\\sigma^2$", "#ffffff", 7.8)
box(8.0, 0.85, 2.2, 0.75, "B$\\rightarrow$A: $Q{=}T_B$, $K,V{=}T_A$\n$+\\beta\\log s_B - d^2/2\\sigma^2$", "#ffffff", 7.8)
ax.text(9.1, 0.5, "+ FFN per stream", ha="center", fontsize=7.5)
arrow(7.35, 2.8, 8.0, 2.45, c="#b05a00"); arrow(7.35, 0.8, 8.0, 1.2, c="#2a5d9f")
arrow(5.9, 2.6, 7.8, 1.55); arrow(5.9, 1.0, 7.8, 1.85)
box(10.8, 1.3, 1.3, 1.0, "concat +\nlinear\nquery pool", CF)
arrow(10.4, 1.8, 10.8, 1.8)
box(12.5, 2.0, 1.4, 0.8, "character\n37 classes\n(0-9, A-Z, Null)", CH, 7.8)
box(12.5, 0.8, 1.4, 0.8, "plate type\n(auxiliary)", CH, 7.8)
arrow(12.1, 1.95, 12.5, 2.4); arrow(12.1, 1.65, 12.5, 1.2)
plt.savefig(out, bbox_inches="tight")
