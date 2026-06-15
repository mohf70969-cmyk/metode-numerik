"""
Soal 11.14 - Gauss-Seidel for Fig 11.5 with slopes of 1 and -1
When slopes of equations are 1 and -1, the system is:
x1 + x2 = c1
x1 - x2 = c2
Gauss-Seidel analysis and convergence behavior.
"""
import numpy as np
import matplotlib.pyplot as plt

# System with slopes 1 and -1 (from Fig 11.5 example)
# x + y = 3
# x - y = 1  => x=2, y=1
A = np.array([
    [1,  1],
    [1, -1]
], dtype=float)
b = np.array([3.0, 1.0])

print("Soal 11.14 - Gauss-Seidel for slopes 1 and -1:")
print("System:")
print("  x1 + x2 = 3")
print("  x1 - x2 = 1")
print(f"\nExact solution: {np.linalg.solve(A, b)}")

# Check diagonal dominance
print("\nDiagonal dominance check:")
for i in range(2):
    off = sum(abs(A[i,j]) for j in range(2) if j != i)
    dom = abs(A[i,i]) > off
    print(f"  Row {i+1}: |diag|={abs(A[i,i])}, off-sum={off} -> dominant={dom}")

print("\nConclusion: The system is NOT diagonally dominant (|1| = |1|).")
print("Gauss-Seidel may not converge or converges very slowly.")

# Demonstrate oscillation
x = np.array([0.0, 0.0])
print(f"\n{'Iter':>5} {'x1':>10} {'x2':>10}")
for it in range(1, 11):
    x[0] = (b[0] - A[0,1]*x[1]) / A[0,0]
    x[1] = (b[1] - A[1,0]*x[0]) / A[1,1]
    print(f"{it:>5} {x[0]:>10.4f} {x[1]:>10.4f}")

print("\nNote: When slope coefficients are equal in magnitude, spectral radius = 1.")
print("The method barely converges or diverges depending on initial guess.")
