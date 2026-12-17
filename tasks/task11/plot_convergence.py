#!/usr/bin/env python3
"""Usage: python plot_convergence.py convergence/gauss
Requires: numpy, matplotlib, Liberation Sans font.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.ticker import MultipleLocator, NullLocator, FormatStrFormatter
import numpy as np

SCHEMES = [
    ('explicit_upwind',         'Explicit / Upwind',          '#0072B2', 'o'),
    ('implicit_upwind',         'Implicit / Upwind',          '#D55E00', 's'),
    ('explicit_minmod',         'Explicit / Minmod',          '#009E73', '^'),
    ('explicit_superbee',       'Explicit / Superbee',        '#B84B83', 'D'),
    ('crank-nicolson_minmod',    'Crank–Nicolson / Minmod',    '#65469D', 'v'),
]
N_MIN = 10
N_MAX_FULL = 10000
N_MAX_ORDER = 9000
N_REFERENCE = 5000  # Upper limit used to choose the readable Y scale.
GRID_STEP = 0.5
DPI = 300


def load_data(folder):
    data = {}
    for key, *_ in SCHEMES:
        path = folder / f'{key}.csv'
        # Original files are whitespace-separated despite the .csv extension.
        with path.open(encoding='utf-8-sig') as file:
            header = file.readline()
            delimiter = next((d for d in (',', ';', '\t') if d in header), None)
            n, error = np.loadtxt(file, delimiter=delimiter, ndmin=2).T
        good_n = np.isfinite(n) & (n > 0)
        n, error = n[good_n], error[good_n]
        order = np.argsort(n)
        data[key] = n[order], error[order]
    return data


def log_errors(error):
    # Leave invalid errors as gaps, never replace them with zero.
    result = np.full(error.shape, np.nan, dtype=float)
    valid = np.isfinite(error) & (error > 0)
    result[valid] = np.log10(error[valid])
    return result


def y_limits(data, n_max, for_order):
    values, reference = [], []
    for n, error in data.values():
        y = log_errors(error)
        valid = np.isfinite(y) & (n >= N_MIN) & (n <= n_max)
        values.extend(y[valid])
        reference.extend(y[valid & (n <= N_REFERENCE)])
    if not values:
        raise ValueError(f'No positive finite errors for N = {N_MIN}..{n_max}')
    # Full plot: all finite values, even very large errors.
    # Order plot: keep every low finite error up to 9000, but set the
    # upper bound from N <= 5000 to avoid domination by TVD blow-ups.
    upper = max(reference) if for_order and reference else max(values)
    lower = min(values)
    step = GRID_STEP if for_order else max(GRID_STEP, np.ceil((upper-lower)/8/5)*5)
    lo = np.floor((lower - 0.08)/step)*step
    hi = np.ceil((upper + 0.08)/step)*step
    return lo, hi, step


def plot(data, output, n_max, for_order=False):
    lo, hi, y_step = y_limits(data, n_max, for_order)
    # Choose the canvas shape from the plotted log-coordinate spans.
    # This avoids large white margins for Step while retaining square cells.
    x_span = np.log10(n_max / N_MIN)
    height = max(3.8, 0.95 + 5.25 * (hi - lo) / x_span) if for_order else 5.4
    fig, ax = plt.subplots(figsize=(6.1, height), layout='constrained')
    for key, label, color, marker in SCHEMES:
        n, error = data[key]
        mask = (n >= N_MIN) & (n <= n_max)
        n, error = n[mask], error[mask]
        y = log_errors(error)
        if for_order:
            # Hide off-scale blow-ups without connecting across missing points.
            # The full plot retains all finite positive values.
            y[(y < lo) | (y > hi)] = np.nan
        ax.plot(np.log10(n), y, label=label, color=color, marker=marker,
                markersize=4.5, markerfacecolor='white', markeredgewidth=1.05,
                linewidth=1.5)
    ax.set(xlabel='Log(N)', ylabel='Log(Error)',
           xlim=(np.log10(N_MIN), np.log10(n_max)), ylim=(lo, hi))
    ax.xaxis.set_major_locator(MultipleLocator(GRID_STEP))
    ax.yaxis.set_major_locator(MultipleLocator(y_step))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FormatStrFormatter('%g'))
    if for_order:
        # Equal physical lengths for equal log10 increments on both axes.
        ax.set_aspect('equal', adjustable='box')
    ax.grid(which='major', color='#d5d5d5', linewidth=.65)
    ax.tick_params(direction='out', length=3.5)
    ax.legend(loc='best' if for_order else 'upper left',
              facecolor='white', edgecolor='#bbbbbb', framealpha=1,
              fancybox=False, borderpad=.65, labelspacing=.55, handlelength=2.3)
    fig.savefig(output, dpi=DPI, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)
    print(f'Saved: {output}')
    if for_order:
        print(f'  Visible Y range: {lo:g}..{hi:g} (log10); off-scale errors are omitted from this view only.')


def main():
    parser = argparse.ArgumentParser(description='Make two grid convergence PNG plots.')
    parser.add_argument('folder', type=Path, help='Folder containing the five CSV files')
    parser.add_argument('--out', type=Path, help='Output directory (default: input folder)')
    args = parser.parse_args()
    folder = args.folder.resolve()
    out = args.out.resolve() if args.out else folder
    if not folder.is_dir():
        parser.error(f'Not a directory: {folder}')
    try:
        findfont('Liberation Sans', fallback_to_default=False)
    except ValueError:
        parser.error('Liberation Sans is not installed. Install the font first.')
    plt.rcParams.update({
        'font.family': 'Liberation Sans', 'font.size': 11,
        'axes.labelsize': 13, 'legend.fontsize': 10,
        'xtick.labelsize': 11, 'ytick.labelsize': 11,
        'axes.linewidth': .8, 'axes.unicode_minus': True,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'axes.axisbelow': True,
    })
    try:
        data = load_data(folder)
        out.mkdir(parents=True, exist_ok=True)
        plot(data, out / f'{folder.name}_all.png', N_MAX_FULL)
        plot(data, out / f'{folder.name}_order.png', N_MAX_ORDER, for_order=True)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
