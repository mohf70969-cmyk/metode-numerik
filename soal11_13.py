"""
Soal 11.13 - Gauss-Seidel with/without relaxation (λ=1.2), es=5%
2x1 - 6x2 - x3  = -38
-3x1 - x2 + 7x3 = -34
-8x1 + x2 - 2x3 = -20
"""
import numpy as np

A_orig = np.array([
    [ 2, -6, -1],
    [-3, -1,  7],
    [-8,  1, -2]
], dtype=float)
b_orig = np.array([-38.0, -34.0, -20.0])

# Rearrange for convergence (larger diagonal)
A = np.array([
    [-8,  1, -2],
    [-3, -1,  7],
    [ 2, -6, -1]
], dtype=float)
b = np.array([-20.0, -34.0, -38.0])

print("Soal 11.13 - Gauss-Seidel with Rearrangement:")
print("Checking diagonal dominance after rearrangement:")
for i in range(3):
    off = sum(abs(A[i,j]) for j in range(3) if j != i)
    print(f"  Row {i+1}: |diag|={abs(A[i,i])}, off-sum={off}, dominant={abs(A[i,i]) > off}")

def gauss_seidel(A, b, es=5.0, lam=1.0, max_iter=200):
    n = len(b)
    x = np.zeros(n)
    for it in range(1, max_iter+1):
        x_old = x.copy()
        for i in range(n):
            s = sum(A[i,j]*x[j] for j in range(n) if j != i)
            x_gs = (b[i] - s) / A[i,i]
            x[i] = lam * x_gs + (1-lam) * x_old[i]
        ea = [abs((x[i]-x_old[i])/x[i])*100 if x[i] != 0 else 0 for i in range(n)]
        ea_max = max(ea)
        if ea_max < es:
            print(f"  Converged in {it} iterations: x={np.round(x, 4)}")
            return x
    print(f"  Not converged after {max_iter} iters: x={np.round(x, 4)}")
    return x

exact = np.linalg.solve(A_orig, b_orig)
print(f"\nExact solution: {exact}")
print("\n(a) Without relaxation (λ=1.0):")
gauss_seidel(A, b, es=5.0, lam=1.0)
print("\n(b) With relaxation (λ=1.2):")
gauss_seidel(A, b, es=5.0, lam=1.2)
