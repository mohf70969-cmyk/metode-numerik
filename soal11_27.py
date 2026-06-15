"""
Soal 11.27 - Steady-state mass balance for 1D canal (differential equation)
0 = D * d²c/dx² - U * dc/dx - k*c
D=2, U=1, k=0.2, c(0)=80, c(10)=20, from x=0 to x=10

Convert to linear algebraic system and solve.
"""
import numpy as np
import matplotlib.pyplot as plt

D = 2.0
U = 1.0
k = 0.2
c0 = 80.0   # c(0)
cL = 20.0   # c(10)
L = 10.0
n_interior = 9  # x = 1,2,...,9

dx = L / (n_interior + 1)  # = 1.0
x_interior = np.linspace(dx, L - dx, n_interior)

# Finite difference: D(c[i-1]-2c[i]+c[i+1])/dx² - U(c[i+1]-c[i-1])/(2dx) - k*c[i] = 0
# Rearranging: a*c[i-1] + b*c[i] + c_coef*c[i+1] = 0
a_coef = D/dx**2 + U/(2*dx)
b_coef = -2*D/dx**2 - k
c_coef = D/dx**2 - U/(2*dx)

print("Soal 11.27 - Steady-State Mass Balance in Canal:")
print(f"D={D}, U={U}, k={k}, c(0)={c0}, c(10)={cL}, dx={dx}")
print(f"Coefficients: a={a_coef}, b={b_coef}, c={c_coef}")

# Build system
A = np.zeros((n_interior, n_interior))
rhs = np.zeros(n_interior)

for i in range(n_interior):
    A[i, i] = b_coef
    if i > 0:
        A[i, i-1] = a_coef
    if i < n_interior - 1:
        A[i, i+1] = c_coef

# Boundary conditions
rhs[0] -= a_coef * c0
rhs[-1] -= c_coef * cL

c_sol = np.linalg.solve(A, rhs)
x_all = np.concatenate([[0], x_interior, [L]])
c_all = np.concatenate([[c0], c_sol, [cL]])

print(f"\nSolution c(x):")
for xi, ci in zip(x_all, c_all):
    print(f"  x={xi:.1f}: c={ci:.4f}")

# Analytical solution
# c = A*exp(r1*x) + B*exp(r2*x)
r1 = (U + np.sqrt(U**2 + 4*D*k)) / (2*D)
r2 = (U - np.sqrt(U**2 + 4*D*k)) / (2*D)
M = np.array([[np.exp(r1*0), np.exp(r2*0)],
              [np.exp(r1*L), np.exp(r2*L)]])
AB = np.linalg.solve(M, [c0, cL])
x_fine = np.linspace(0, L, 200)
c_exact = AB[0]*np.exp(r1*x_fine) + AB[1]*np.exp(r2*x_fine)

plt.figure(figsize=(9, 5))
plt.plot(x_fine, c_exact, 'b-', label='Analytical', lw=2)
plt.plot(x_all, c_all, 'ro--', label='Finite Difference (FD)', ms=8)
plt.xlabel('x (distance)'); plt.ylabel('c (concentration)')
plt.title('Soal 11.27 - Steady-State Concentration in Canal')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('soal11_27_canal.png', dpi=100); plt.close()
print("\nPlot saved: soal11_27_canal.png")
