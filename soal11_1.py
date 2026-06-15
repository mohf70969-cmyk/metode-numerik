"""
Soal 11.1 - Tridiagonal System: LU Decomposition and Unit Vectors
Perform same calculations as Example 11.1 and 11.3 for tridiagonal system:
[0.8  -0.4   0  ] [x1]   [41 ]
[-0.4  0.8  -0.4] [x2] = [25 ]
[0    -0.4   0.8] [x3]   [105]
"""
import numpy as np

A = np.array([
    [0.8, -0.4,  0.0],
    [-0.4, 0.8, -0.4],
    [0.0, -0.4,  0.8]
])
b = np.array([41.0, 25.0, 105.0])

# (a) LU decomposition manually (Thomas algorithm for tridiagonal)
def thomas_algorithm(a_diag, b_diag, c_diag, d):
    n = len(d)
    c = c_diag.copy().astype(float)
    d = d.copy().astype(float)
    b = b_diag.copy().astype(float)
    a = a_diag.copy().astype(float)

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

a_sub = np.array([0.0, -0.4, -0.4])   # subdiagonal
b_dia = np.array([0.8,  0.8,  0.8])   # main diagonal
c_sup = np.array([-0.4, -0.4,  0.0])  # superdiagonal

x = thomas_algorithm(a_sub, b_dia, c_sup, b)
print("Soal 11.1 - Thomas Algorithm (Tridiagonal):")
print(f"  x1 = {x[0]:.4f}")
print(f"  x2 = {x[1]:.4f}")
print(f"  x3 = {x[2]:.4f}")

# (b) Matrix inverse via numpy for verification
A_inv = np.linalg.inv(A)
print("\nMatrix Inverse [A]^-1:")
print(A_inv)

x_verify = A_inv @ b
print(f"\nVerification x = A_inv @ b: {x_verify}")
