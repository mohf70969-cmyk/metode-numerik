"""
Soal 11.18 - Electronics Company Production (Linear System from Table)
Transistors: 4 copper, 1 zinc, 2 glass per unit
Resistors:   3 copper, 3 zinc, 1 glass per unit
Comp. chips: 2 copper, 1 zinc, 3 glass per unit

Available: 960 copper, 510 zinc, 610 glass.
Solve for: number of transistors (T), resistors (R), computer chips (C).
"""
import numpy as np

# Component matrix: rows = materials, cols = products
A = np.array([
    [4, 3, 2],   # copper
    [1, 3, 1],   # zinc
    [2, 1, 3]    # glass
], dtype=float)
b = np.array([960.0, 510.0, 610.0])

print("Soal 11.18 - Production Planning:")
print("Component requirements per unit:")
print("              Transistors  Resistors  Comp.Chips")
print(f"  Copper:          4          3          2")
print(f"  Zinc:            1          3          1")
print(f"  Glass:           2          1          3")
print(f"\nAvailable: Copper={b[0]}, Zinc={b[1]}, Glass={b[2]}")

x = np.linalg.solve(A, b)
print(f"\nSolution:")
print(f"  Transistors (T) = {x[0]:.2f}")
print(f"  Resistors   (R) = {x[1]:.2f}")
print(f"  Comp. Chips (C) = {x[2]:.2f}")

print(f"\nVerification:")
print(f"  Copper used:  {A[0] @ x:.1f} (available: {b[0]})")
print(f"  Zinc used:    {A[1] @ x:.1f} (available: {b[1]})")
print(f"  Glass used:   {A[2] @ x:.1f} (available: {b[2]})")

# Inverse and transpose
A_inv = np.linalg.inv(A)
print(f"\nMatrix inverse [A]^-1:\n{np.round(A_inv, 6)}")
A_T = A.T
print(f"\nMatrix transpose [A]^T:\n{A_T}")
