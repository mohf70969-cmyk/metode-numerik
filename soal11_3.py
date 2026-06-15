"""
Soal 11.3 - Tridiagonal System (Crank-Nicolson) using Thomas Algorithm
Solve the larger tridiagonal system as part of Crank-Nicolson algorithm:
[2.01475  -0.020875   0         0        0      ] [T1]   [4.175 ]
[-0.020875  2.01475  -0.020875  0        0      ] [T2] = [0     ]
[0        -0.020875  2.01475  -0.020875  0      ] [T3]   [0     ]
[0         0        -0.020875  2.01475  -0.020875] [T4]   [2.0875]
"""
import numpy as np

# From image: 5x5 tridiagonal system
d = 2.01475
e = -0.020875

n = 4
A = np.zeros((n, n))
for i in range(n):
    A[i, i] = d
    if i > 0:
        A[i, i-1] = e
    if i < n-1:
        A[i, i+1] = e

b = np.array([4.175, 0.0, 0.0, 2.0875])

def thomas_algorithm(A, b):
    n = len(b)
    a = np.zeros(n); c = np.zeros(n)
    diag = np.diag(A).copy().astype(float)
    rhs = b.copy().astype(float)
    for i in range(n):
        if i > 0: a[i] = A[i, i-1]
        if i < n-1: c[i] = A[i, i+1]

    for i in range(1, n):
        w = a[i] / diag[i-1]
        diag[i] -= w * c[i-1]
        rhs[i] -= w * rhs[i-1]

    x = np.zeros(n)
    x[-1] = rhs[-1] / diag[-1]
    for i in range(n-2, -1, -1):
        x[i] = (rhs[i] - c[i] * x[i+1]) / diag[i]
    return x

x = thomas_algorithm(A, b)
print("Soal 11.3 - Crank-Nicolson Tridiagonal System:")
for i, xi in enumerate(x, 1):
    print(f"  T{i} = {xi:.6f}")

print("\nVerification A @ x =", np.round(A @ x, 6))
print("Expected b        =", b)
