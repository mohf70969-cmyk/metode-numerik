"""
Soal 11.6 - Cholesky Decomposition by Hand
Perform Cholesky decomposition of symmetric system:
[8   20  15] [x1]   [100]
[20  80  50] [x2] = [250]
[15  50  60] [x3]   [100]
"""
import numpy as np

A = np.array([
    [8,  20, 15],
    [20, 80, 50],
    [15, 50, 60]
], dtype=float)

b = np.array([100.0, 250.0, 100.0])

# Manual Cholesky
n = A.shape[0]
L = np.zeros((n, n))

for j in range(n):
    s = sum(L[j, k]**2 for k in range(j))
    L[j, j] = np.sqrt(A[j, j] - s)
    for i in range(j+1, n):
        s2 = sum(L[i, k] * L[j, k] for k in range(j))
        L[i, j] = (A[i, j] - s2) / L[j, j]

print("Soal 11.6 - Manual Cholesky Decomposition:")
print("L =\n", np.round(L, 6))
print("\nVerification L @ L^T =\n", np.round(L @ L.T, 4))

# Solve
y = np.linalg.solve(L, b)
x = np.linalg.solve(L.T, y)
print("\nSolution x:", np.round(x, 6))
print("Verification A @ x =", np.round(A @ x, 4))
