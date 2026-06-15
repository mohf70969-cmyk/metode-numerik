"""
Soal 11.28 - Pentadiagonal System Solver
Bandwidth of 5 (2 above and 2 below main diagonal).
Test with the given 5x5 system:
[ 8  -2  -1   0   0] [x1]   [5]
[-2   9  -4  -1   0] [x2]   [2]
[-1  -3   7  -1  -2] [x3] = [1]
[ 0  -4  -2  12  -5] [x4]   [1]
[ 0   0  -7  -3  15] [x5]   [5]
"""
import numpy as np

def pentadiagonal_solver(A, b):
    """
    Solve pentadiagonal system using Gaussian elimination with partial pivoting.
    Efficient for bandwidth-5 systems.
    """
    n = len(b)
    Aug = np.hstack([A.astype(float).copy(), b.astype(float).reshape(-1,1)])

    for col in range(n):
        # Partial pivoting within bandwidth
        max_row = col + np.argmax(np.abs(Aug[col:min(col+3, n), col]))
        Aug[[col, max_row]] = Aug[[max_row, col]]

        if Aug[col, col] == 0:
            raise ValueError(f"Zero pivot at column {col}")

        Aug[col] /= Aug[col, col]
        # Eliminate within bandwidth (2 rows below)
        for row in range(col+1, min(col+3, n)):
            Aug[row] -= Aug[row, col] * Aug[col]

    # Back substitution
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = Aug[i, n] - sum(Aug[i, j] * x[j] for j in range(i+1, n))
    return x

A = np.array([
    [ 8, -2, -1,  0,  0],
    [-2,  9, -4, -1,  0],
    [-1, -3,  7, -1, -2],
    [ 0, -4, -2, 12, -5],
    [ 0,  0, -7, -3, 15]
], dtype=float)
b = np.array([5.0, 2.0, 1.0, 1.0, 5.0])

print("Soal 11.28 - Pentadiagonal System Solver:")
print("A =\n", A)
print("b =", b)

x = pentadiagonal_solver(A, b)
x_exact = np.linalg.solve(A, b)

print(f"\nPentadiagonal solver: {np.round(x, 6)}")
print(f"NumPy exact:          {np.round(x_exact, 6)}")
print(f"Match: {np.allclose(x, x_exact)}")

print(f"\nVerification A @ x = {np.round(A @ x, 4)}")
print(f"Expected b         = {b}")

# Demonstrate general pentadiagonal structure
print("\n--- General Pentadiagonal Pattern ---")
print("Non-zero bands: [-2, -1, 0, +1, +2] from main diagonal")
print("Structure preserves sparsity; direct solve is O(n) for pure banded systems.")
