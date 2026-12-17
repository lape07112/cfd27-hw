import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

N, norm = np.loadtxt("3_conv.csv", delimiter=",",
                     skiprows=1, unpack=True)

x = np.log10(np.sqrt(N))
y = np.log10(norm)

fig, ax = plt.subplots(figsize=(3.8, 8))

ax.plot(x, y, marker="o", linewidth=1.3, markersize=4)

ax.set_xlabel(r"$\log_{10}(\sqrt{N})$")
ax.set_ylabel(r"$\log_{10}(\mathrm{norm})$")

ax.xaxis.set_major_locator(MultipleLocator(1))
ax.yaxis.set_major_locator(MultipleLocator(1))
ax.xaxis.set_minor_locator(MultipleLocator(0.2))
ax.yaxis.set_minor_locator(MultipleLocator(0.2))

ax.grid(which="major", linewidth=0.6, alpha=0.6)
ax.grid(which="minor", linewidth=0.3, alpha=0.25)

ax.set_aspect("equal")
ax.set_xlim(0.8, 3.2)
ax.set_ylim(-5, 0)

plt.tight_layout(pad=0.3)
plt.savefig("3_conv.png", dpi=300,
            bbox_inches="tight", pad_inches=0.05)
plt.show()
