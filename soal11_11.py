"""
Soal 11.11 - Gauss-Seidel until ea < 5%
10x1 + 2x2 - x3  = 27
-3x1 - 6x2 + 2x3 = -61.5
x1  + x2 + 5x3   = -21.5
"""
import numpy as np

A = np.array([
    [10,  2, -1],
    [-3, -6,  2],
    [ 1,  1,  5]
], dtype=float)
b = np.array([27.0, -61.5, -21.5])

# Check diagonal dominance
print("Soal 11.11 - Gauss-Seidel:")
print("Checking diagonal dominance:")
for i in range(3):
    row_sum = sum(abs(A[i, j]) for j in range(3) if j != i)
    dominant = "YES" if abs(A[i, i]) > row_sum else "NO"
    print(f"  Row {i+1}: |A[{i},{i}]|={abs(A[i,i]):.1f} vs sum={row_sum:.1f} -> {dominant}")

def gauss_seidel(A, b, es=5.0, max_iter=100):
    n = len(b)
    x = np.zeros(n)
    print(f"\n{'Iter':>5} {'x1':>12} {'x2':>12} {'x3':>12} {'ea_max':>12}")
    for it in range(1, max_iter+1):
        x_old = x.copy()
        for i in range(n):
            s = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - s) / A[i, i]
        ea = [abs((x[i] - x_old[i]) / x[i]) * 100 if x[i] != 0 else 0 for i in range(n)]
        ea_max = max(ea)
        print(f"{it:>5} {x[0]:>12.6f} {x[1]:>12.6f} {x[2]:>12.6f} {ea_max:>11.4f}%")
        if ea_max < es:
            print(f"\nConverged in {it} iterations.")
            return x
    return x

x = gauss_seidel(A, b)
print(f"\nSolution: x1={x[0]:.4f}, x2={x[1]:.4f}, x3={x[2]:.4f}")
print(f"Exact:    {np.linalg.solve(A, b)}")
