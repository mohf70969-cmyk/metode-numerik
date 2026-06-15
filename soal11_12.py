"""
Soal 11.12 - Gauss-Seidel with/without relaxation (λ=0.95), es=5%
-3x1 + x2 + 12x3 = 50
6x1 - x2 - x3    = 3
6x1 + 9x2 + x3   = 40
"""
import numpy as np

A_orig = np.array([
    [-3,  1, 12],
    [ 6, -1, -1],
    [ 6,  9,  1]
], dtype=float)
b_orig = np.array([50.0, 3.0, 40.0])

# Rearrange for diagonal dominance
A = np.array([
    [12, -3,  1],
    [-1,  6,  6],
    [ 1, -1, -3]  # needs to be swapped
], dtype=float)

# Proper rearrangement
A = np.array([
    [12, -3,  1],
    [-1, -1,  6],
    [-3,  1,  6]  # try different ordering
], dtype=float)

# Best rearrangement: row3 from eq3, row2 from eq1, row1 from eq2
A = np.array([
    [ 6,  9,  1],
    [-3,  1, 12],
    [ 6, -1, -1]
], dtype=float)
b = np.array([40.0, 50.0, 3.0])

# Check diagonal dominance
print("Soal 11.12 - Rearranged System:")
for i in range(3):
    off = sum(abs(A[i,j]) for j in range(3) if j != i)
    print(f"  Row {i+1}: |A[{i},{i}]|={abs(A[i,i])}, off-diag sum={off}, dominant={abs(A[i,i]) > off}")

def gauss_seidel(A, b, es=5.0, lam=1.0, max_iter=200):
    n = len(b)
    x = np.zeros(n)
    for it in range(1, max_iter+1):
        x_old = x.copy()
        for i in range(n):
            s = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_gs = (b[i] - s) / A[i, i]
            x[i] = lam * x_gs + (1 - lam) * x_old[i]
        ea = [abs((x[i]-x_old[i])/x[i])*100 if x[i] != 0 else 0 for i in range(n)]
        ea_max = max(ea)
        if ea_max < es:
            print(f"  Converged in {it} iterations: x={np.round(x, 4)}")
            return x
    print(f"  Max iter reached: x={np.round(x, 4)}")
    return x

exact = np.linalg.solve(A, b)
print(f"\nExact solution: {exact}")

print("\n(a) Without relaxation (λ=1.0):")
x1 = gauss_seidel(A, b, es=5.0, lam=1.0)
print("\n(b) With relaxation (λ=0.95):")
x2 = gauss_seidel(A, b, es=5.0, lam=0.95)
