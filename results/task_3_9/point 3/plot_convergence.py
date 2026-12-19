"""Create four convergence plots from transport1_fvm_convergence.csv."""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullFormatter


CSV_NAME = "transport1_fvm_convergence.csv"
RELATIVE = Path("results/task_3_9/point 3") / CSV_NAME
STYLES = {
    "Explicit/Upwind": ("#1856a0", "o", "-"),
    "Explicit/Minmod": ("#e07800", "s", "--"),
    "Explicit/Superbee": ("#bd2858", "^", "-"),
    "Crank-Nicolson/Central": ("#7245ae", "D", "--"),
    "Crank-Nicolson/Minmod": ("#008472", "v", "-"),
}


def find_csv():
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).expanduser().resolve()
    for path in (
        Path(__file__).with_name(CSV_NAME),
        Path("/app") / RELATIVE,
        Path.home() / "CFDCourse27" / RELATIVE,
        Path.cwd() / RELATIVE,
        Path.cwd() / CSV_NAME,
    ):
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Pass the path to {CSV_NAME} as the first argument.")


def draw(rows, norm, full, folder):
    fig, ax = plt.subplots(figsize=(9, 10 if full else 17.4))
    if full:
        fig.subplots_adjust(left=.135, right=.975, top=.855, bottom=.099)
    else:
        fig.subplots_adjust(left=.135, right=.975, top=.92, bottom=.05)
    ax.set_xscale("log", base=10)
    ax.set_yscale("log", base=10)
    ax.set_xlim(10**.85, 10**4.15)
    ax.set_ylim((1e-8, 1e25) if full else (10**-6.3, 10**.3))
    if full:
        ax.set_box_aspect(1)
    else:
        # Equal lengths for a decade on either axis.
        ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000]))
    ax.xaxis.set_minor_locator(FixedLocator(
        [10**(i / 4) for i in range(5, 16) if i % 4]))
    powers = range(-5, 23, 5) if full else range(-6, 1)
    minor = ([p / 2 for p in range(-15, 50, 10)] if full else
             [p / 4 for p in range(-25, 2) if p % 4])
    ax.yaxis.set_major_locator(FixedLocator([10.0**p for p in powers]))
    ax.yaxis.set_minor_locator(FixedLocator([10**p for p in minor]))
    import math
    ax.xaxis.set_major_formatter(lambda x, pos: f"{math.log10(x):.0f}")
    ax.yaxis.set_major_formatter(lambda y, pos: f"{math.log10(y):.0f}")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", color="#b4c1cf", linewidth=.92)
    ax.grid(which="minor", color="#dae1e9", linewidth=.72)
    ax.tick_params(labelsize=14)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"$\log_{10} N$", fontsize=16)
    ax.set_ylabel(rf"$\log_{{10}} L_{norm}$", fontsize=16, rotation=90, labelpad=12)
    for spine in ax.spines.values():
        spine.set_color("#8793a1")

    for i, (name, (color, marker, style)) in enumerate(STYLES.items()):
        points = sorted((int(r["N"]), float(r[f"norm{norm}"]))
                        for r in rows if r["scheme"] == name)
        # Omit the two outliers only in the enlarged view.
        if not full:
            points = [(n, y) for n, y in points if y <= ax.get_ylim()[1]]
        if not points:
            raise ValueError(f"No data for {name}")
        x, y = zip(*points)
        ax.plot(x, y, color=color, marker=marker, ls=style, ms=8, lw=2.2,
                markerfacecolor="white", label=name, zorder=6-i)

    handles, labels = ax.get_legend_handles_labels()
    for ids, height in [([0, 1, 2], .985), ([3, 4], .943 if full else .961)]:
        fig.legend([handles[i] for i in ids], [labels[i] for i in ids],
                   ncol=len(ids), loc="upper center", bbox_to_anchor=(.55, height),
                   frameon=False, handlelength=2.6, columnspacing=1.4, fontsize=13)
    view = "full" if full else "zoom"
    output = folder / f"L{norm}_{view}.png"
    fig.savefig(output, dpi=400)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    source = find_csv()
    with source.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    for metric in (1, 2):
        for full_range in (False, True):
            draw(data, metric, full_range, source.parent)
