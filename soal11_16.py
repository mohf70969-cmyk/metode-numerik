"""
Soal 11.16 - Compute Inverse and Condition Number (row-sum norm) for two systems:
(a) [1 4 9] [x1]   [14]
    [4 9 16] [x2] = [29]
    [9 16 25] [x3]  [50]

(b) 4x4 system
"""
import numpy as np

# (a) 3x3 system
A3 = np.array([
    [1,  4,  9],
    [4,  9, 16],
    [9, 16, 25]
], dtype=float)
b3 = np.array([14.0, 29.0, 50.0])

# (b) 4x4 system
A4 = np.array([
    [1,  4,  9, 16],
    [4,  9, 16, 25],
    [9, 16, 25, 36],
    [16, 25, 36, 49]
], dtype=float)
b4 = np.array([30.0, 54.0, 86.0, 126.0])

def row_sum_norm(A):
    return np.max(np.sum(np.abs(A), axis=1))

def condition_number_row_norm(A):
    A_inv = np.linalg.inv(A)
    return row_sum_norm(A) * row_sum_norm(A_inv)

print("Soal 11.16 - Matrix Inverse and Condition Number:")

print("\n(a) 3x3 System:")
try:
    A3_inv = np.linalg.inv(A3)
    print("Inverse A^-1:\n", np.round(A3_inv, 6))
    cond = condition_number_row_norm(A3)
    print(f"Row-sum norm of A: {row_sum_norm(A3):.4f}")
    print(f"Row-sum norm of A^-1: {row_sum_norm(A3_inv):.4f}")
    print(f"Condition number (row-sum): {cond:.4f}")
    print(f"Condition number (numpy): {np.linalg.cond(A3):.4f}")
    x3 = np.linalg.solve(A3, b3)
    print(f"Solution: {np.round(x3, 4)}")
    print("Note: all x's should be 1:", np.allclose(x3, 1))
except np.linalg.LinAlgError:
    print("Matrix is singular!")

print("\n(b) 4x4 System:")
try:
    A4_inv = np.linalg.inv(A4)
    print("Inverse A^-1:\n", np.round(A4_inv, 4))
    cond4 = condition_number_row_norm(A4)
    print(f"Condition number (row-sum): {cond4:.4f}")
    print(f"Condition number (numpy): {np.linalg.cond(A4):.4e}")
    x4 = np.linalg.solve(A4, b4)
    print(f"Solution: {np.round(x4, 4)}")
    print("Note: all x's should be 1:", np.allclose(x4, 1, atol=1e-6))
except np.linalg.LinAlgError:
    print("Matrix is singular!")
