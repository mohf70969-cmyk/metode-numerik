"""
Soal 11.7 - Cholesky Decomposition of Diagonal Matrix
Compute Cholesky decomposition of:
[A] = [[9, 0, 0],
       [0, 25, 0],
       [0, 0, 4]]
Verify results make sense in terms of Eqs. (11.3) and (11.4).
"""
import numpy as np

A = np.array([
    [9,  0,  0],
    [0, 25,  0],
    [0,  0,  4]
], dtype=float)

L = np.linalg.cholesky(A)
print("Soal 11.7 - Cholesky of Diagonal Matrix:")
print("A =\n", A)
print("\nL =\n", L)
print("\nFor a diagonal matrix, L = sqrt(A_ii) on diagonal.")
print("L[0,0] = sqrt(9)  =", np.sqrt(9))
print("L[1,1] = sqrt(25) =", np.sqrt(25))
print("L[2,2] = sqrt(4)  =", np.sqrt(4))
print("\nVerification L @ L^T =\n", L @ L.T)
print("Matches A:", np.allclose(L @ L.T, A))
