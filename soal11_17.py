"""
Soal 11.17 - Nonlinear Simultaneous Equations (Excel Solver equivalent in Python)
f(x,y) = 4 - y - 2x^2 = 0
g(x,y) = 8 - y^2 - 4x = 0

(a) Find two pairs of (x,y) satisfying both equations.
(b) Using initial guesses x=-6 to 6, y=-6 to 6, determine which yield each solution.
"""
import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt

def system(vars):
    x, y = vars
    f = 4 - y - 2*x**2
    g = 8 - y**2 - 4*x
    return [f, g]

print("Soal 11.17 - Nonlinear Simultaneous Equations:")
print("f(x,y) = 4 - y - 2x² = 0")
print("g(x,y) = 8 - y² - 4x = 0\n")

# (a) Find solutions using multiple initial guesses
solutions = []
initial_guesses = [(x0, y0) for x0 in np.arange(-6, 7, 2) for y0 in np.arange(-6, 7, 2)]

for x0, y0 in initial_guesses:
    try:
        sol = fsolve(system, [x0, y0], full_output=True)
        x_sol, info, ier, msg = sol
        if ier == 1:  # converged
            residual = np.max(np.abs(system(x_sol)))
            if residual < 1e-8:
                # Round to avoid duplicates
                rounded = tuple(np.round(x_sol, 4))
                if rounded not in solutions:
                    solutions.append(rounded)
    except:
        pass

print("(a) Solutions found:")
for i, (x, y) in enumerate(solutions, 1):
    print(f"  Solution {i}: x = {x:.4f}, y = {y:.4f}")
    print(f"    f = {4 - y - 2*x**2:.6f}, g = {8 - y**2 - 4*x:.6f}")

# (b) Basin of attraction
print("\n(b) Basin of attraction for initial guesses x,y ∈ [-6, 6]:")
grid_size = 13
xs = np.linspace(-6, 6, grid_size)
ys = np.linspace(-6, 6, grid_size)

basins = {}
for x0 in xs:
    for y0 in ys:
        try:
            sol = fsolve(system, [x0, y0], full_output=True)
            x_sol, _, ier, _ = sol
            if ier == 1 and np.max(np.abs(system(x_sol))) < 1e-8:
                key = tuple(np.round(x_sol, 2))
                if key not in basins:
                    basins[key] = []
                basins[key].append((round(x0, 1), round(y0, 1)))
        except:
            pass

for sol_key, guesses in basins.items():
    print(f"\n  Solution ({sol_key[0]:.2f}, {sol_key[1]:.2f}) reached from:")
    print(f"  {guesses[:6]}{'...' if len(guesses)>6 else ''}")

# Plot
fig, ax = plt.subplots(figsize=(8, 6))
x_plot = np.linspace(-4, 4, 400)
y1 = 4 - 2*x_plot**2
y2_pos = np.sqrt(np.maximum(8 - 4*x_plot, 0))
y2_neg = -np.sqrt(np.maximum(8 - 4*x_plot, 0))

ax.plot(x_plot, y1, 'b-', label='f: y = 4 - 2x²')
ax.plot(x_plot, y2_pos, 'r-', label='g: y = ±√(8-4x)')
ax.plot(x_plot, y2_neg, 'r-')
for x, y in solutions:
    ax.plot(x, y, 'ko', ms=10, zorder=5)
    ax.annotate(f'({x:.2f}, {y:.2f})', (x, y), textcoords="offset points", xytext=(10, 5))
ax.set_xlim(-4, 4); ax.set_ylim(-6, 6)
ax.axhline(0, color='k', lw=0.5); ax.axvline(0, color='k', lw=0.5)
ax.grid(True, alpha=0.3); ax.legend(); ax.set_title('Soal 11.17 - Nonlinear System')
ax.set_xlabel('x'); ax.set_ylabel('y')
plt.tight_layout(); plt.savefig('soal11_17_plot.png', dpi=100); plt.close()
print("\nPlot saved: soal11_17_plot.png")
