"""Run beside transport2_fvm.csv or pass the CSV path as an argument."""
import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("transport2_fvm.csv")
with src.open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

styles = {
    "Explicit/Upwind": ("#1856a0", "o", "-"),
    "Explicit/Minmod": ("#e07800", "s", "--"),
    "Explicit/Superbee": ("#bd2858", "^", "-"),
    "Crank-Nicolson/Central": ("#7245ae", "D", "--"),
    "Crank-Nicolson/Minmod": ("#008472", "v", "-"),
}

def draw(key, label, filename):
    fig, ax = plt.subplots(figsize=(9, 6.6))
    fig.subplots_adjust(left=.13, right=.97, top=.82, bottom=.12)
    for name, (color, marker, style) in styles.items():
        points = sorted((float(r["t"]), float(r[key])) for r in rows if r["scheme"] == name)
        t, values = zip(*points)
        ax.plot(t, values, color=color, marker=marker, ls=style, lw=2.1,
                ms=6, markevery=4, label=name, markerfacecolor="white")
    ax.set_xlim(-.015, 2.015)
    ax.xaxis.set_major_locator(MultipleLocator(.25))
    ax.xaxis.set_minor_locator(MultipleLocator(.05))
    ax.set_xlabel("$t$", fontsize=16)
    ax.set_ylabel(label, rotation=0, labelpad=23, fontsize=16)
    ax.tick_params(labelsize=12)
    ax.grid(color="#c9d2dc", lw=.8)
    ax.set_axisbelow(True)
    for tick, line in zip(ax.get_yticks(), ax.get_ygridlines()):
        if abs(tick) < 1e-12:
            line.set_visible(False)
    for spine in ax.spines.values():
        spine.set_color("#8793a1")
    lines, names = ax.get_legend_handles_labels()
    for group, height in [(slice(0, 3), .99), (slice(3, 5), .93)]:
        fig.legend(lines[group], names[group], loc="upper center", ncol=3,
                   bbox_to_anchor=(.53, height), frameon=False, fontsize=12)
    fig.savefig(filename, dpi=200)
    plt.close(fig)

draw("norm1", "$L_1$", "L1_time.png")
draw("norm2", "$L_2$", "L2_time.png")
draw("e_max", "$e_{max}$", "e_max_time.png")