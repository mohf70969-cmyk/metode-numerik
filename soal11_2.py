"""
Soal 11.2 - Matrix Inverse via LU Decomposition and Unit Vectors
Determine matrix inverse for Example 11.1 based on LU decomposition and unit vectors.
"""
import numpy as np
from scipy.linalg import lu

A = np.array([
    [0.8, -0.4,  0.0],
    [-0.4, 0.8, -0.4],
    [0.0, -0.4,  0.8]
])

# LU decomposition
P, L, U = lu(A)
print("Soal 11.2 - LU Decomposition:")
print("L =\n", L)
print("U =\n", U)

# Compute inverse using unit vectors
n = A.shape[0]
A_inv = np.zeros((n, n))
for i in range(n):
    e = np.zeros(n)
    e[i] = 1.0
    col = np.linalg.solve(A, e)
    A_inv[:, i] = col

print("\nMatrix Inverse (via unit vectors):")
print(A_inv)
print("\nVerification A @ A_inv ≈ I:")
print(np.round(A @ A_inv, 8))
