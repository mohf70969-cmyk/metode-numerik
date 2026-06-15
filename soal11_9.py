"""
Soal 11.9 - Gauss-Seidel for Coupled Reactors (Prob 10.8), es=5%
15c1 - 3c2 - c3 = 3300
-3c1 + 18c2 - 6c3 = 1200
-4c1 - c2 + 12c3 = 2400
"""
import numpy as np

A = np.array([
    [15, -3,  -1],
    [-3, 18,  -6],
    [-4, -1,  12]
], dtype=float)
b = np.array([3300.0, 1200.0, 2400.0])

def gauss_seidel(A, b, es=5.0, lam=1.0, max_iter=200):
    n = len(b)
    x = np.zeros(n)
    print(f"{'Iter':>5} {'c1':>12} {'c2':>12} {'c3':>12} {'ea_max':>12}")
    for it in range(1, max_iter+1):
        x_old = x.copy()
        for i in range(n):
            s = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_new = (b[i] - s) / A[i, i]
            x[i] = lam * x_new + (1 - lam) * x_old[i]
        ea = [abs((x[i] - x_old[i]) / x[i]) * 100 if x[i] != 0 else 0 for i in range(n)]
        ea_max = max(ea)
        print(f"{it:>5} {x[0]:>12.4f} {x[1]:>12.4f} {x[2]:>12.4f} {ea_max:>11.4f}%")
        if ea_max < es:
            print(f"\nConverged in {it} iterations.")
            return x
    return x

print("=== Gauss-Seidel (no relaxation) ===")
x = gauss_seidel(A, b, es=5.0, lam=1.0)
print(f"\nSolution: c1={x[0]:.4f}, c2={x[1]:.4f}, c3={x[2]:.4f}")
print(f"Exact:    {np.linalg.solve(A, b)}")
