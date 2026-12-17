import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

N, norm_first, norm_second = np.loadtxt("2_conv.csv", delimiter=",",
                                        skiprows=1, unpack=True)

x = np.log10(N)
y_first = np.log10(norm_first)
y_second = np.log10(norm_second)

fig, ax = plt.subplots(figsize=(4.2, 8))

ax.plot(x, y_first, marker="o", linewidth=1.3, markersize=4,
        label="First order")
ax.plot(x, y_second, marker="o", linewidth=1.3, markersize=4,
        label="Second order")

ax.set_xlabel(r"$\log_{10}(N)$")
ax.set_ylabel(r"$\log_{10}(\mathrm{norm})$")

ax.xaxis.set_major_locator(MultipleLocator(1))
ax.yaxis.set_major_locator(MultipleLocator(1))
ax.xaxis.set_minor_locator(MultipleLocator(0.2))
ax.yaxis.set_minor_locator(MultipleLocator(0.2))

ax.grid(which="major", linewidth=0.6, alpha=0.6)
ax.grid(which="minor", linewidth=0.3, alpha=0.25)

ax.set_aspect("equal")
ax.set_xlim(1, 5)
ax.set_ylim(-9, 0)
ax.legend()

plt.tight_layout(pad=0.3)
plt.savefig("2_conv.png", dpi=300,
            bbox_inches="tight", pad_inches=0.05)
plt.show()
