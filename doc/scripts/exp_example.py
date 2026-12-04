import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.legendre import leggauss

Un = []


def numer(x, u):
    x = np.asarray(x)
    return np.polyval(u[::-1], x)


for N in range(2, 15):

    def exact(x):
        return np.exp(x)

    def aij(i, j):
        return j / (i + j) - 1 / (i + j + 1)

    a = np.fromfunction(aij, (N, N))
    b = np.zeros(N)

    # boundary condition
    a[0, :] = 0
    a[0, 0] = 1
    b[0] = exact(0)

    u = np.linalg.solve(a, b)
    Un.append(u)

    def L2_error_exact(u):
        n = 200
        xi, w = leggauss(n)
        xq = 0.5 * (xi + 1)
        wq = 0.5 * w
        e = exact(xq) - np.polyval(u[::-1], xq)
        return np.sqrt(np.sum(wq * e**2))

    print(f"{N} {L2_error_exact(u)}")

x = np.linspace(0.0, 1.0, 1000)
plt.plot(x, exact(x), label=f"exact", linewidth=3, color="black")
plt.plot(x, numer(x, Un[0]), label=f"numer: N={2}", linewidth=2, linestyle="--")
plt.plot(x, numer(x, Un[1]), label=f"numer: N={3}", linewidth=2, linestyle="--")
plt.plot(
    x,
    numer(x, Un[2]),
    label=f"numer: N={4}",
    linewidth=2,
    linestyle="--",
    color="yellow",
)

plt.xlabel("$x$")
plt.ylabel("$u$")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
