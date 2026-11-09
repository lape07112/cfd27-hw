import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.legendre import leggauss


# --- всё, что нужно для МКЭ (из прошлого сообщения) ---
def solve_fem(k, N, nq=4):
    h = 1.0 / N
    x = np.linspace(0, 1, N + 1)
    A = np.zeros((N + 1, N + 1))
    b = np.zeros(N + 1)
    Aloc = 0.5 * np.array([[-1.0, 1.0], [-1.0, 1.0]])
    xi, w = leggauss(nq)
    xi = 0.5 * (xi + 1)
    w = 0.5 * w
    for j in range(N):
        A[j : j + 2, j : j + 2] += Aloc
        xq = x[j] + h * xi
        fq = 2 * np.pi * k * np.cos(2 * np.pi * k * xq)
        b[j] += h * np.sum(w * (1 - xi) * fq)
        b[j + 1] += h * np.sum(w * xi * fq)
    A[0, :] = 0
    A[0, 0] = 1
    b[0] = 0
    # cond = np.linalg.cond(A)
    cond = 0
    u = np.linalg.solve(A, b)
    return x, u, cond


def exact(x, k):
    return np.sin(2 * np.pi * k * x)


def L2_err(x, u, k):
    xi, w = leggauss(200)
    xq = 0.5 * (xi + 1)
    wq = 0.5 * w
    # интерполяция u_h на xq (кусочно-линейная)
    uh = np.interp(xq, x, u)
    e = exact(xq, k) - uh
    return np.sqrt(np.sum(wq * e**2))


k = 3.0
results = []
for N in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000):
    x, u, cond = solve_fem(k, N)
    err = L2_err(x, u, k)
    results.append((N, err, cond, x, u))
    # print(f"N={N:4d}  err={err:.3e}  cond={cond:.3e}")
    print(f"{N} {err}")

# x = np.linspace(0.0, 1.0, 1000)
# plt.plot(x, exact(x, k), label=f'exact', linewidth=3, color='black')
# colors = ['blue', 'green', 'red']
# i = 0
# for (N, e, c, x, u) in results:
#     color = colors[i]
#     i += 1
#     plt.plot(x, u, label=f'numer: N={N}', linewidth=2, linestyle='--', color=color)

# plt.xlabel('$x$')
# plt.ylabel('$u$')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()
