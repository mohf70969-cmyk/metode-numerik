"""
Soal 11.20 - 6D Vandermonde Matrix: Spectral Condition Number
x1=4, x2=2, x3=7, x4=10, x5=3, x6=5
Compare digits lost vs expected from condition number.
"""
import numpy as np

x_vals = np.array([4.0, 2.0, 7.0, 10.0, 3.0, 5.0])
n = len(x_vals)

# Vandermonde matrix: V[i,j] = x_i^j (j from 0 to n-1)
V = np.vander(x_vals, increasing=True)
print("Soal 11.20 - 6D Vandermonde Matrix:")
print("x values:", x_vals)
print("\nVandermonde Matrix V:")
print(V)

cond_spectral = np.linalg.cond(V)
cond_1 = np.linalg.cond(V, 1)
cond_inf = np.linalg.cond(V, np.inf)
digits_lost = np.log10(cond_spectral)

print(f"\nCondition Numbers:")
print(f"  Spectral (2-norm): {cond_spectral:.6e}")
print(f"  1-norm:            {cond_1:.6e}")
print(f"  inf-norm:          {cond_inf:.6e}")
print(f"\nDigits of precision lost: ~{digits_lost:.1f}")
print(f"Remaining significant digits (from 15): ~{max(0, 15 - digits_lost):.1f}")

# Solve Vx = b where b = V @ ones (expected solution = all ones)
b = V @ np.ones(n)
x_sol = np.linalg.solve(V, b)
max_err = np.max(np.abs(x_sol - 1))
print(f"\nMax error solving V @ x = b (expected x=[1,1,...,1]): {max_err:.2e}")
print(f"Actual solution: {np.round(x_sol, 6)}")
