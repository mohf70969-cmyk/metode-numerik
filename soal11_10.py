"""
Soal 11.10 - Jacobi Iteration for Coupled Reactors (same as Prob 11.9)
"""
import numpy as np

A = np.array([
    [15, -3,  -1],
    [-3, 18,  -6],
    [-4, -1,  12]
], dtype=float)
b = np.array([3300.0, 1200.0, 2400.0])

def jacobi(A, b, es=5.0, max_iter=200):
    n = len(b)
    x = np.zeros(n)
    print(f"{'Iter':>5} {'c1':>12} {'c2':>12} {'c3':>12} {'ea_max':>12}")
    for it in range(1, max_iter+1):
        x_new = np.zeros(n)
        for i in range(n):
            s = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i, i]
        ea = [abs((x_new[i] - x[i]) / x_new[i]) * 100 if x_new[i] != 0 else 0 for i in range(n)]
        ea_max = max(ea)
        x = x_new.copy()
        print(f"{it:>5} {x[0]:>12.4f} {x[1]:>12.4f} {x[2]:>12.4f} {ea_max:>11.4f}%")
        if ea_max < es:
            print(f"\nConverged in {it} iterations.")
            return x
    print("Max iterations reached.")
    return x

print("=== Jacobi Iteration ===")
x = jacobi(A, b, es=5.0)
print(f"\nSolution: c1={x[0]:.4f}, c2={x[1]:.4f}, c3={x[2]:.4f}")
print(f"Exact:    {np.linalg.solve(A, b)}")
