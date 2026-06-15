"""
Soal 11.21 - MATLAB-equivalent: Augmented Identity Matrix [A|I]
Given square matrix [A], create augmented matrix [A|I] using numpy.
"""
import numpy as np

A = np.array([
    [1, 4,  9],
    [4, 9, 16],
    [9, 16, 25]
], dtype=float)

n = A.shape[0]
I = np.eye(n)
Aug = np.hstack([A, I])

print("Soal 11.21 - Augmented Matrix [A|I]:")
print("A =\n", A)
print("\nIdentity I =\n", I)
print("\nAugmented [A|I] =\n", Aug)

# Gauss elimination on augmented matrix to find inverse
def gauss_inverse(A):
    n = A.shape[0]
    Aug = np.hstack([A.copy(), np.eye(n)])
    for col in range(n):
        # Pivot
        max_row = np.argmax(np.abs(Aug[col:, col])) + col
        Aug[[col, max_row]] = Aug[[max_row, col]]
        if Aug[col, col] == 0:
            raise ValueError("Singular matrix")
        Aug[col] /= Aug[col, col]
        for row in range(n):
            if row != col:
                Aug[row] -= Aug[row, col] * Aug[col]
    return Aug[:, n:]

try:
    A_inv = gauss_inverse(A)
    print("\nMatrix Inverse (Gauss-Jordan):\n", np.round(A_inv, 6))
    print("\nVerification A @ A_inv:\n", np.round(A @ A_inv, 6))
except Exception as e:
    print(f"\nError: {e}")
    print("Matrix is singular or near-singular.")
    print("Numpy cond:", np.linalg.cond(A))
