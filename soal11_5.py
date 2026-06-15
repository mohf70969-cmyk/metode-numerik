"""
Soal 11.5 - Cholesky Decomposition for Symmetric System
Same as Example 11.2 for:
[6   15   55 ] [a0]   [152.6 ]
[15  55  225 ] [a1] = [585.6 ]
[55 225  979 ] [a2]   [2488.8]
"""
import numpy as np

A = np.array([
    [6,   15,   55],
    [15,  55,  225],
    [55, 225,  979]
], dtype=float)

b = np.array([152.6, 585.6, 2488.8])

# Cholesky decomposition
L = np.linalg.cholesky(A)
print("Soal 11.5 - Cholesky Decomposition:")
print("L =\n", np.round(L, 6))

# Forward substitution: L @ y = b
y = np.linalg.solve(L, b)
print("\nForward substitution y:", np.round(y, 6))

# Back substitution: L^T @ x = y
x = np.linalg.solve(L.T, y)
print("Back substitution x (= a0, a1, a2):", np.round(x, 6))
print("\nVerification A @ x =", np.round(A @ x, 4))
print("Expected b        =", b)
