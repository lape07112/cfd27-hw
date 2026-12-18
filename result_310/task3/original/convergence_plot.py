from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# T3. Читаем таблицу из папки со скриптом
folder = Path(__file__).resolve().parent
data = np.genfromtxt(folder.parent / "convergence.csv", delimiter=",",
                     names=True, dtype=None, encoding="utf-8")

# T3. Цвет и маркер каждой схемы
styles = [
    ("UPWIND", "#145DAA", "s", 7),
    ("MINMOD", "#8042A3", "o", 9),
    ("VANLEER", "#D53536", "^", 5)
]


# T3. График сходимости по образцу рис. 17, стр. 114
def plot_convergence(metric, label, title):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")

    for scheme, color, marker, size in styles:
        rows = data[data["scheme"] == scheme]
        rows = np.sort(rows, order="N")

        # По обеим осям откладываем десятичные логарифмы
        if np.any(rows[metric] <= 0):
            raise ValueError(f"{scheme}, {metric} — логарифм требует положительных значений")

        x = np.log10(rows["N"])
        y = np.log10(rows[metric])

        ax.plot(x, y, label=scheme, color=color, linewidth=1.8,
                marker=marker, markersize=size, markeredgewidth=1.6,
                markerfacecolor="white" if scheme == "MINMOD" else color)

    ax.set_title(title, fontsize=15, pad=12)
    ax.set_xlabel(r"$\log_{10} N$", fontsize=13)
    ax.set_ylabel(r"$\log_{10}(" + label + r")$", fontsize=13)
    ax.set_xticks(np.arange(1, 5.1, 0.5))
    ax.set_xlim(0.9, 5.1)
    ax.grid(color="#D5DFE8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False)

    fig.savefig(folder / f"convergence_{metric}.png", dpi=300)


plot_convergence("L1", "L_1", "Среднее абсолютное отклонение")
plot_convergence("L2", "L_2", "Среднеквадратичное отклонение")
plot_convergence("ef", "e_f", "Ошибка положения фронта")
plot_convergence("e_delta", r"e_\Delta", "Ширина размазывания фронта")

plt.show()
