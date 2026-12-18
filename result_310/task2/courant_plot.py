from pathlib import Path
folder = Path(__file__).resolve().parent
import numpy as np
import matplotlib.pyplot as plt


# T2. Чтение результатов расчёта
upwind = np.loadtxt(folder / "courant_upwind.csv", delimiter=",", skiprows=1)
minmod = np.loadtxt(folder / "courant_minmod.csv", delimiter=",", skiprows=1)


# T2. Построение графика числа Куранта
def plot_courant(data, scheme, limit):

    # Время и числа Куранта
    time = data[:, 0]
    c_exact = data[:, 1]
    c_approx = data[:, 2]

    plt.figure(figsize=(9, 5))

    # Точное число Куранта
    plt.plot(time, c_exact, color="blue",
             linewidth=1.5, label="Точная формула")

    # Приближённое число Куранта
    plt.plot(time, c_approx, color="red",
             linewidth=1.5, label="Приближённая формула")

    # Граница устойчивости
    plt.axhline(y=limit, color="black", linestyle="--",
                linewidth=1.2, label=f"Предельное число Куранта c = {limit}")

    # Оформление графика
    plt.xlabel("t", fontsize=14)
    plt.ylabel("c", fontsize=14)
    plt.title(scheme, fontsize=14)

    plt.xlim(0, 0.4)
    plt.ylim(0, limit * 1.1)

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=11)

    plt.tight_layout()

    # Сохранение графика
    plt.savefig(folder / f"courant_{scheme}.png", dpi=300)


# T2. Построение графиков для двух схем
plot_courant(upwind, "UPWIND", 1.0)
plot_courant(minmod, "MINMOD", 0.5)

# T2. Сравнение чисел Куранта для UPWIND и MINMOD
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Точная формула
axes[0].plot(upwind[:, 0], upwind[:, 1],
             color="blue", label="UPWIND")

axes[0].plot(minmod[:, 0], minmod[:, 1],
             color="red", linestyle="--", label="MINMOD")

axes[0].set_title("Точная формула")
axes[0].set_ylim(0.10, 0.145)

# Приближённая формула
axes[1].plot(upwind[:, 0], upwind[:, 2],
             color="blue", label="UPWIND")

axes[1].plot(minmod[:, 0], minmod[:, 2],
             color="red", linestyle="--", label="MINMOD")

axes[1].set_title("Приближённая формула")
axes[1].set_ylim(0.08, 0.22)

# Общее оформление графиков
for ax in axes:
    ax.set_xlabel("t", fontsize=14)
    ax.set_ylabel("c", fontsize=14)
    ax.set_xlim(0, 0.4)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig(folder / "courant_comparison.png", dpi=300)

plt.show()
