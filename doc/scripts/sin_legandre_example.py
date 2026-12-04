import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.legendre import leggauss, legvander, legval, legder


# ------------------------------------------------------------
# Точное решение и правая часть
# ------------------------------------------------------------
def exact(x, k):
    return np.sin(2 * np.pi * k * x)


def rhs(x, k):
    return 2 * np.pi * k * np.cos(2 * np.pi * k * x)


# ------------------------------------------------------------
# Сборка матрицы A_ij = ∫ P_i P_j' dx  и правой части b_i = ∫ P_i f dx
# на [0,1], базис — сдвинутые полиномы Лежандра P_n(2x-1)
# ------------------------------------------------------------
def build_system(k, N, nq=None):
    if nq is None:
        nq = 2 * N + 20
    xi, w = leggauss(nq)
    xq = 0.5 * (xi + 1.0)  # узлы на [0,1]
    wq = 0.5 * w  # веса на [0,1]
    tq = 2.0 * xq - 1.0  # [-1,1] для legval

    V = np.zeros((nq, N))  # V[q,j]  = P_j(x_q)
    dV = np.zeros((nq, N))  # dV[q,j] = P_j'(x_q)

    for j in range(N):
        c = np.zeros(N)
        c[j] = 1.0
        V[:, j] = legval(tq, c)
        dV[:, j] = legval(tq, legder(c))

    # A_ij = sum_q w_q P_i(x_q) P_j'(x_q)
    A = (V * wq[:, None]).T @ dV  # (N, N)

    # b_i = sum_q w_q P_i(x_q) f(x_q)
    fq = rhs(xq, k)
    b = V.T @ (wq * fq)  # (N,)

    return A, b


# ------------------------------------------------------------
# Граничное условие u(0) = 0:  sum_j (-1)^j c_j = 0
# Заменяем строку i=0 на (-1)^j, b_0 = 0
# ------------------------------------------------------------
def apply_bc(A, b, N):
    A = A.copy()
    b = b.copy()
    A[0, :] = (-1.0) ** np.arange(N)
    b[0] = 0.0
    return A, b


# ------------------------------------------------------------
# Вычисление u_N(x) = sum_j c_j P_j(2x-1)
# ------------------------------------------------------------
def eval_solution(c, x):
    x = np.asarray(x)
    t = 2.0 * x - 1.0
    V = legvander(t, len(c) - 1)  # (len(x), N)
    return V @ c


# ------------------------------------------------------------
# L2-норма ошибки через квадратуру Гаусса—Лежандра
# ------------------------------------------------------------
def L2_error(c, k, nq=400):
    xi, w = leggauss(nq)
    xq = 0.5 * (xi + 1.0)
    wq = 0.5 * w
    uh = eval_solution(c, xq)
    e = exact(xq, k) - uh
    return np.sqrt(np.sum(wq * e**2))


# ------------------------------------------------------------
# Решение задачи
# ------------------------------------------------------------
def solve_legendre(k, N, nq=None):
    A, b = build_system(k, N, nq)
    cond = np.linalg.cond(A)
    print("cond before", cond)
    A, b = apply_bc(A, b, N)
    cond = np.linalg.cond(A)
    c = np.linalg.solve(A, b)
    return c, cond


# ------------------------------------------------------------
# Прогон и таблица
# ------------------------------------------------------------
if __name__ == "__main__":
    k = 1.0
    Ns = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]

    print(f"{'N':>4}  {'err_L2':>12}  {'cond(A)':>12}")
    print("-" * 34)
    errs, conds = [], []
    for N in Ns:
        c, cond = solve_legendre(k, N)
        err = L2_error(c, k)
        errs.append(err)
        conds.append(cond)
        print(f"{N:>4}  {err:>12.3e}  {cond:>12.3e}")

    # --------------------------------------------------------
    # Графики
    # --------------------------------------------------------
    xq = np.linspace(0, 1, 1000)

    plt.figure(figsize=(11, 4))

    # (1) решения
    plt.subplot(1, 2, 1)
    plt.plot(xq, exact(xq, k), "k-", linewidth=3, label="exact")
    for N in [2, 4, 6, 10]:
        c, _ = solve_legendre(k, N)
        plt.plot(xq, eval_solution(c, xq), "--", label=f"Legendre N={N}")
    plt.xlabel("$x$")
    plt.ylabel("$u$")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.title(f"$u=\\sin(2\\pi kx)$, $k={k}$")

    # (2) сходимость и обусловленность
    plt.subplot(1, 2, 2)
    Ns_arr = np.array(Ns)
    plt.semilogy(Ns_arr, errs, "o-", label=r"$\|u-u_N\|_{L^2}$")
    plt.semilogy(Ns_arr, conds, "s-", label=r"$\mathrm{cond}(A)$")
    plt.xlabel("$N$")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.title("Сходимость и обусловленность (Лежандр)")

    plt.tight_layout()
    plt.show()
