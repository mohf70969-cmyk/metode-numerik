"""
Soal 11.22 - Write system of equations in matrix form and solve:
50  = 5x1 - 7x2
4x2 + 7x3 + 30 = 0
x1 - 7x3 = 40 - 3x2 + 5x1
"""
import numpy as np

# Rearranging equations:
# Eq1: 5x1 - 7x2 + 0x3 = 50
# Eq2: 0x1 + 4x2 + 7x3 = -30
# Eq3: x1 - 7x3 = 40 - 3x2 + 5x1
#   => x1 - 5x1 + 3x2 - 7x3 = 40
#   => -4x1 + 3x2 - 7x3 = 40

A = np.array([
    [ 5, -7,  0],
    [ 0,  4,  7],
    [-4,  3, -7]
], dtype=float)
b = np.array([50.0, -30.0, 40.0])

print("Soal 11.22 - Matrix Form and Solution:")
print("System of equations:")
print("  50 = 5x1 - 7x2")
print("  4x2 + 7x3 + 30 = 0")
print("  x1 - 7x3 = 40 - 3x2 + 5x1")
print("\nRearranged:")
print("  5x1 - 7x2 + 0x3 = 50")
print("  0x1 + 4x2 + 7x3 = -30")
print("  -4x1 + 3x2 - 7x3 = 40")

print("\nMatrix [A]:")
print(A)
print("\nVector {b}:", b)

x = np.linalg.solve(A, b)
print(f"\nSolution:")
print(f"  x1 = {x[0]:.6f}")
print(f"  x2 = {x[1]:.6f}")
print(f"  x3 = {x[2]:.6f}")

# Transpose and inverse
print(f"\nTranspose [A]^T:\n{A.T}")
A_inv = np.linalg.inv(A)
print(f"\nInverse [A]^-1:\n{np.round(A_inv, 6)}")
print(f"\nVerification: {np.round(A @ x, 4)} should equal {b}")
