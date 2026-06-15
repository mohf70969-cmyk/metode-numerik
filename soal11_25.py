"""
Soal 11.25 - Cholesky Decomposition Program (duplicating Example 11.2)
"""
import numpy as np

def cholesky_decompose(A):
    """Manual Cholesky decomposition: A = L @ L^T"""
    n = A.shape[0]
    L = np.zeros((n, n))
    for j in range(n):
        s = sum(L[j, k]**2 for k in range(j))
        val = A[j, j] - s
        if val <= 0:
            raise ValueError(f"Matrix not positive definite at ({j},{j}): {val}")
        L[j, j] = np.sqrt(val)
        for i in range(j+1, n):
            s2 = sum(L[i, k] * L[j, k] for k in range(j))
            L[i, j] = (A[i, j] - s2) / L[j, j]
    return L

def cholesky_solve(L, b):
    """Solve A @ x = b using Cholesky factor L."""
    n = len(b)
    # Forward: L @ y = b
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - sum(L[i, k] * y[k] for k in range(i))) / L[i, i]
    # Back: L^T @ x = y
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - sum(L[j, i] * x[j] for j in range(i+1, n))) / L[i, i]
    return x

# Example 11.2 system
A = np.array([
    [6,  15,  55],
    [15, 55, 225],
    [55, 225, 979]
], dtype=float)
b = np.array([152.6, 585.6, 2488.8])

print("Soal 11.25 - Cholesky Decomposition Program:")
print("System A @ x = b:")
print("A =\n", A)
print("b =", b)

L = cholesky_decompose(A)
print("\nCholesky factor L =\n", np.round(L, 6))
print("\nVerification L @ L^T =\n", np.round(L @ L.T, 4))

x = cholesky_solve(L, b)
print(f"\nSolution: {np.round(x, 6)}")
print(f"Verification A @ x = {np.round(A @ x, 4)}")
print(f"Expected b         = {b}")
print(f"Match: {np.allclose(A @ x, b)}")
