import matplotlib.pyplot as plt
import numpy as np

# Сетка значений индикатора гладкости r
r = np.linspace(-0.5, 3.5, 1000)
r_pos = np.maximum(0, r)

# 1. Границы общей зоны TVD: 0 <= Phi(r) <= min(2r, 2)
tvd_upper = np.minimum(2 * r_pos, 2.0)
tvd_lower = np.zeros_like(r)

# 2. Границы зоны TVD 2-го порядка точности (Sweby region)
# При r in: r <= Phi <= min(2r, 1)
# При r >= 1:      1 <= Phi <= min(r, 2)
sweby_lower = np.where(r <= 0, 0, np.where(r < 1, r, 1.0))
sweby_upper = np.where(
    r <= 0, 0, np.where(r < 1, np.minimum(2 * r, 1.0), np.minimum(r, 2.0))
)

# 3. Ограничители потока
minmod = np.maximum(0.0, np.minimum(1.0, r))
van_leer = (r + np.abs(r)) / (1.0 + np.abs(r))
mc = np.maximum(0.0, np.minimum(np.minimum(2.0 * r, (1.0 + r) / 2.0), 2.0))
superbee = np.maximum(0.0, np.maximum(np.minimum(2.0 * r, 1.0), np.minimum(r, 2.0)))

# Настройка графика
fig, ax = plt.subplots(figsize=(9, 6), dpi=150)

# Заливка общей зоны TVD (бледно-серая)
ax.fill_between(
    r, tvd_lower, tvd_upper, color="#e0e0e0", alpha=0.5, label="Общая зона TVD"
)

# Заливка зоны TVD 2-го порядка (чуть темнее, чтобы выделить коридор)
ax.fill_between(
    r,
    sweby_lower,
    sweby_upper,
    color="#b0c4de",
    alpha=0.45,
    label="Зона TVD 2-го порядка",
)

# Отрисовка кривых ограничителей
ax.plot(r, superbee, color="#d62728", lw=2.2, label="Superbee")
ax.plot(r, mc, color="#ff7f0e", lw=2.2, linestyle="-", label="MC")
ax.plot(r, van_leer, color="#2ca02c", lw=2.4, label="van Leer")
ax.plot(r, minmod, color="#1f77b4", lw=2.2, label="Minmod")

# Точка гладкого решения (1, 1)
ax.scatter([1], [1], color="black", zorder=5, s=40)
ax.annotate(
    "$(1, 1)$",
    xy=(1, 1),
    xytext=(1.08, 0.88),
    fontsize=11,
    fontweight="bold",
)

# Оси и оформление
ax.axhline(0, color="black", lw=0.8)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(-0.3, 3.2)
ax.set_ylim(-0.15, 2.3)

ax.set_xlabel(r"$r$", fontsize=14)
ax.set_ylabel(r"$\Phi(r)$", fontsize=14)

ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper left", frameon=True, fontsize=10.5)

plt.tight_layout()
plt.savefig("../img/sweby_diagram.pdf", format="pdf")
plt.show()
print("DONE")
