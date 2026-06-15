"""
Soal 11.26 - Gauss-Seidel Program (duplicating Example 11.3 results)
"""
import numpy as np

def gauss_seidel(A, b, x0=None, es=1e-4, max_iter=200, lam=1.0, verbose=True):
    """
    Gauss-Seidel iterative solver.
    Returns: solution x, number of iterations, convergence history
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.copy().astype(float)
    history = []

    if verbose:
        print(f"{'Iter':>5} " + " ".join(f"{'x'+str(i+1):>12}" for i in range(n)) + f" {'ea_max%':>10}")

    for it in range(1, max_iter+1):
        x_old = x.copy()
        for i in range(n):
            s = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_gs = (b[i] - s) / A[i, i]
            x[i] = lam * x_gs + (1 - lam) * x_old[i]

        ea = [abs((x[i]-x_old[i])/x[i])*100 if x[i] != 0 else 0 for i in range(n)]
        ea_max = max(ea)
        history.append((it, x.copy(), ea_max))

        if verbose:
            print(f"{it:>5} " + " ".join(f"{xi:>12.6f}" for xi in x) + f" {ea_max:>10.4f}%")

        if ea_max < es * 100:
            if verbose: print(f"\nConverged in {it} iterations.")
            return x, it, history

    if verbose: print("Max iterations reached.")
    return x, max_iter, history

# Example 11.3 from text (3x3 diagonally dominant)
A = np.array([
    [8,  2, -2],
    [2,  9, -1],
    [-2, -1, 7]
], dtype=float)
b = np.array([8.0, 10.0, -5.0])

print("Soal 11.26 - Gauss-Seidel Program (Example 11.3):")
x, iters, _ = gauss_seidel(A, b, es=0.01, verbose=True)
print(f"\nFinal: x = {np.round(x, 6)}")
print(f"Exact: {np.round(np.linalg.solve(A, b), 6)}")
