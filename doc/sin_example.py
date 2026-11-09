import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.legendre import leggauss

Un = []
Nn = []
K = 1


def numer(x, u):
    x = np.asarray(x)
    return np.polyval(u[::-1], x)


for N in range(2, 35):

    def exact(x):
        return np.sin(2 * K * np.pi * x)

    def aij(i, j):
        return j / (i + j)

    # def build_b(N):
    #     ret = np.zeros(N)
    #     c_prev = 0
    #     s_prev = 0
    #     c_prev = np.sin(2*np.pi*K)/(2*np.pi*K)          # C_0
    #     s_prev = (1 - np.cos(2*np.pi*K))/(2*np.pi*K)    # S_0
    #     ret[0] = 2*np.pi*K*c_prev                        # b_0 (но b[0] заменится граничным)
    #     for i in range(1, N):
    #         c = -i/2/np.pi/K * s_prev
    #         s = -1.0/2/np.pi/K + i/2/np.pi/K * c_prev
    #         ret[i] = 2*np.pi*K*c
    #         c_prev = c
    #         s_prev = s
    #     return ret
    def build_b(N):
        ret = np.zeros(N)
        w = 2 * np.pi * K
        sin_w = np.sin(w)
        cos_w = np.cos(w)
        C = sin_w / w  # C_0
        S = (1 - cos_w) / w  # S_0
        ret[0] = w * C  # b_0 (заменится граничным)
        for i in range(1, N):
            C_new = sin_w / w - i / w * S
            S_new = -cos_w / w + i / w * C
            ret[i] = w * C_new
            C, S = C_new, S_new
        return ret

    a = np.fromfunction(aij, (N, N))
    b = build_b(N)

    # boundary condition
    a[0, :] = 0
    a[0, 0] = 1
    b[0] = exact(0)

    u = np.linalg.solve(a, b)
    Un.append(u)
    Nn.append(N)

    def L2_error_exact(u):
        n = 200
        xi, w = leggauss(n)
        xq = 0.5 * (xi + 1)
        wq = 0.5 * w
        e = exact(xq) - np.polyval(u[::-1], xq)
        return np.sqrt(np.sum(wq * e**2))

    cond = np.linalg.cond(a)
    # print(f"{N} {L2_error_exact(u)}")
    print(f"{N} {cond}")

x = np.linspace(0.0, 1.0, 1000)
plt.plot(x, exact(x), label=f"exact", linewidth=3, color="black")
for N, U in list(zip(Nn, Un))[0:3]:
    plt.plot(x, numer(x, U), label=f"numer: N={N}", linewidth=2, linestyle="--")

plt.xlabel("$x$")
plt.ylabel("$u$")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
