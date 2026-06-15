"""
Soal 11.24 - Thomas Algorithm Program (duplicating Example 11.1 results)
User-friendly tridiagonal solver verified against Example 11.1.
"""
import numpy as np

def thomas_solver(a, b, c, d):
    """
    Thomas algorithm for tridiagonal system.
    a: subdiagonal (a[0] unused)
    b: main diagonal
    c: superdiagonal (c[n-1] unused)
    d: RHS
    """
    n = len(d)
    c = c.copy().astype(float)
    d = d.copy().astype(float)
    b = b.copy().astype(float)
    a = a.copy().astype(float)

    # Forward sweep
    for i in range(1, n):
        w = a[i] / b[i-1]
        b[i] -= w * c[i-1]
        d[i] -= w * d[i-1]

    # Back substitution
    x = np.zeros(n)
    x[-1] = d[-1] / b[-1]
    for i in range(n-2, -1, -1):
        x[i] = (d[i] - c[i] * x[i+1]) / b[i]
    return x

# Example 11.1 from text: tridiagonal system
print("Soal 11.24 - Thomas Algorithm (Duplicating Example 11.1):")

# System from Prob 11.1
a_sub = np.array([0.0, -0.4, -0.4])
b_dia = np.array([0.8,  0.8,  0.8])
c_sup = np.array([-0.4, -0.4,  0.0])
d_rhs = np.array([41.0, 25.0, 105.0])

x = thomas_solver(a_sub, b_dia, c_sup, d_rhs)
print(f"Solution: x1={x[0]:.6f}, x2={x[1]:.6f}, x3={x[2]:.6f}")

# Verify
A = np.diag(b_dia) + np.diag(a_sub[1:], -1) + np.diag(c_sup[:-1], 1)
print(f"Verification: A @ x = {np.round(A @ x, 4)}")
print(f"Expected b        = {d_rhs}")
print(f"Match: {np.allclose(A @ x, d_rhs)}")

# General input interface
print("\n--- General Thomas Algorithm Interface ---")
print("Input format: n, then subdiag, maindiag, superdiag, rhs")
n = 4
a = np.array([0, -1, -1, -1], dtype=float)
b = np.array([3,  3,  3,  3], dtype=float)
c = np.array([-1, -1, -1,  0], dtype=float)
d = np.array([2,  1,  1,  2], dtype=float)
x2 = thomas_solver(a, b, c, d)
print(f"Test 4x4 system solution: {np.round(x2, 6)}")
