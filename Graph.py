# -*- coding: utf-8 -*-
import math
import os
import re
import sys

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Путь к файлу с выводом теста [poisson2-convergence] ----
args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0] if args else r"convergence_raw.txt"

# ---- Парсинг ----
data = {}  # (grad, skew, n_iter) -> [(h, err)]
current = None
key = None

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        m = re.match(r"===\s+(\w+)\s*/\s*(\w+)\s+===", line)
        if m:
            current = (m.group(1), m.group(2))
            continue

        m = re.match(r"\s+iters=(\d+):", line)
        if m and current:
            key = current + (int(m.group(1)),)
            data[key] = []
            continue

        m = re.match(r"\s+\S+\s+N=\d+\s+h=([\d.eE+-]+)\s+err=([\d.eE+-]+)", line)
        if m and current and key:
            data[key].append((float(m.group(1)), float(m.group(2))))

print("Найдено серий:", len(data))

# ---- Базовый вариант без поправки ----
# Для SkewMethod::Rotation при iters=0 матрица совпадает с исходным Problem2D
# (|c'| = 1, поправки нет). Для Projection / InverseProj при iters=0 схема
# несогласованна (|c'| изменён, поправка опущена), поэтому их iters=0
# как базовую линию НЕ используем - берём Rotation / iters=0 для всех графиков.
baseline = None
for (g, s, ni), pts in sorted(data.items()):
    if s == "Rotation" and ni == 0 and pts:
        baseline = sorted(pts)
        break
if baseline is None:
    sys.exit("В файле нет серии Rotation / iters=0 - не из чего взять базовый вариант")


def order(p1, p2):
    """Наблюдаемый порядок между двумя точками (h, err)."""
    return math.log(p1[1] / p2[1]) / math.log(p1[0] / p2[0])


out_dir = os.path.dirname(os.path.abspath(path)) or "."
pairs = sorted(set((g, s) for g, s, _ in data.keys()))
iters_sorted = sorted(set(ni for _, _, ni in data.keys() if ni > 0))
colors = plt.cm.viridis([0.15 + 0.7 * i / max(1, len(iters_sorted) - 1) for i in range(len(iters_sorted))])

summary = []

for grad, skew in pairs:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    # базовый вариант
    ax.loglog(
        [p[0] for p in baseline],
        [p[1] for p in baseline],
        "s--",
        color="black",
        label="без поправки",
        linewidth=1.6,
        markersize=6,
    )
    rows = [("без поправки", baseline)]

    # варианты с поправкой
    for color, n_iter in zip(colors, iters_sorted):
        k = (grad, skew, n_iter)
        if k not in data or not data[k]:
            continue
        pts = sorted(data[k])
        ax.loglog(
            [p[0] for p in pts],
            [p[1] for p in pts],
            "o-",
            color=color,
            label=f"{n_iter} итер.",
            linewidth=1.6,
            markersize=6,
        )
        rows.append((f"{n_iter} итер.", pts))

    # Опорные наклоны: выходят из самой крупной сетки базового варианта,
    # чтобы их можно было сравнивать с реальными кривыми
    h_max, e_max = max(baseline)
    h_min = min(p[0] for p in baseline)
    hh = [h_max, h_min]
    ax.loglog(hh, [e_max * (h / h_max) ** 1 for h in hh], "k:", alpha=0.5, linewidth=1, label=r"$O(h)$")
    ax.loglog(hh, [e_max * (h / h_max) ** 2 for h in hh], "k-.", alpha=0.5, linewidth=1, label=r"$O(h^2)$")

    ax.set_xlabel("h (характерный размер ячейки)")
    ax.set_ylabel("L2-норма ошибки")
    ax.set_title(f"Сеточная сходимость: {grad} / {skew}")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()

    out_png = os.path.join(out_dir, f"conv_{grad}_{skew}.png")
    fig.savefig(out_png, dpi=150)
    print("Сохранено:", out_png)

    # порядок по двум последним интервалам и усреднённый по сеткам, кроме самой грубой
    # (самая грубая сетка недоразрешает решение, там порядок не асимптотический)
    for name, pts in rows:
        pts = sorted(pts, reverse=True)  # от крупной сетки к мелкой
        o_last = order(pts[-2], pts[-1])
        o_avg = order(pts[1], pts[-1])
        summary.append((grad, skew, name, pts[-1][1], o_last, o_avg))

print("\nГрадиент / касательная / вариант  | ошибка на самой мелкой сетке | порядок (2 последние сетки) | порядок (без самой грубой)")
for grad, skew, name, e_fin, o_last, o_avg in summary:
    print(f"{grad:12s} {skew:11s} {name:13s} | {e_fin:10.3e} | {o_last:5.2f} | {o_avg:5.2f}")

if "--show" in sys.argv:
    plt.show()
