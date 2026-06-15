"""
Soal 11.15 - Identify sets that Gauss-Seidel cannot solve iteratively.
Show divergence criteria for three sets of equations.
"""
import numpy as np

sets = {
    "Set One": {
        "A": np.array([
            [9, 3, 1],
            [-6, 8, 6],
            [2, 2, -6]
        ], dtype=float),
        "b": np.array([13.0, 2.0, 6.0])
    },
    "Set Two": {
        "A": np.array([
            [1, 6, 8],
            [4, 5, -3],
            [2, -2, 4]
        ], dtype=float),
        "b": np.array([8.0, 5.0, 4.0])
    },
    "Set Three": {
        "A": np.array([
            [-3, 4, 5],
            [-2, 2, -4],
            [5, 2, 6]
        ], dtype=float),
        "b": np.array([6.0, -3.0, 1.0])
    }
}

def check_diagonal_dominance(A):
    n = A.shape[0]
    dominant = True
    for i in range(n):
        off = sum(abs(A[i,j]) for j in range(n) if j != i)
        if abs(A[i,i]) <= off:
            dominant = False
    return dominant

def spectral_radius(A):
    # Gauss-Seidel iteration matrix
    D = np.diag(np.diag(A))
    L = np.tril(A, -1)
    U = np.triu(A, 1)
    M = -np.linalg.inv(D + L) @ U
    eigenvalues = np.linalg.eigvals(M)
    return max(abs(eigenvalues))

def gauss_seidel_test(A, b, es=5.0, max_iter=50):
    n = len(b)
    x = np.zeros(n)
    for it in range(1, max_iter+1):
        x_old = x.copy()
        for i in range(n):
            s = sum(A[i,j]*x[j] for j in range(n) if j != i)
            x[i] = (b[i] - s) / A[i,i]
        if np.any(np.abs(x) > 1e10):
            return x, it, "DIVERGED"
        ea = [abs((x[i]-x_old[i])/x[i])*100 if x[i] != 0 else 0 for i in range(n)]
        if max(ea) < es:
            return x, it, "CONVERGED"
    return x, max_iter, "NO CONVERGENCE"

print("Soal 11.15 - Convergence Analysis for Three Sets:")
print("="*60)

for name, data in sets.items():
    A, b = data["A"], data["b"]
    print(f"\n{name}:")
    dom = check_diagonal_dominance(A)
    print(f"  Diagonal dominance: {dom}")
    try:
        sr = spectral_radius(A)
        print(f"  Spectral radius ρ = {sr:.4f} ({'< 1: CONVERGES' if sr < 1 else '>= 1: DIVERGES'})")
    except:
        print("  Spectral radius: could not compute")
    x, iters, status = gauss_seidel_test(A, b)
    exact = np.linalg.solve(A, b)
    print(f"  Gauss-Seidel status: {status} (after {iters} iters)")
    print(f"  Exact solution: {np.round(exact, 4)}")

print("\n\nConclusion:")
print("Sets with spectral radius >= 1 cannot converge with Gauss-Seidel.")
print("Diagonal dominance is sufficient (but not necessary) for convergence.")
