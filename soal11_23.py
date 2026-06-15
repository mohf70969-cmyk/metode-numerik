"""
Soal 11.23 - Operations Count: Gauss Elimination vs Thomas Algorithm
Plot operations vs n (from n=2 to n=20).
"""
import numpy as np
import matplotlib.pyplot as plt

n_vals = np.arange(2, 21)

# Gauss elimination (no pivoting): O(2n^3/3)
def ops_gauss(n):
    return (2/3) * n**3 + (3/2)*n**2 - (7/6)*n  # standard formula

# Thomas algorithm: O(8n) = linear
def ops_thomas(n):
    return 8 * n  # ~8 operations per row (forward + back)

gauss_ops = [ops_gauss(n) for n in n_vals]
thomas_ops = [ops_thomas(n) for n in n_vals]

print("Soal 11.23 - Operations Count Comparison:")
print(f"{'n':>4} {'Gauss':>12} {'Thomas':>12} {'Ratio':>10}")
for n, g, t in zip(n_vals, gauss_ops, thomas_ops):
    print(f"{n:>4} {g:>12.0f} {t:>12.0f} {g/t:>10.1f}x")

plt.figure(figsize=(10, 6))
plt.plot(n_vals, gauss_ops, 'b-o', label='Gauss Elimination ~ O(2n³/3)', ms=6)
plt.plot(n_vals, thomas_ops, 'r-s', label='Thomas Algorithm ~ O(8n)', ms=6)
plt.xlabel('n (system size)')
plt.ylabel('Number of operations')
plt.title('Soal 11.23 - Gauss Elimination vs Thomas Algorithm')
plt.legend()
plt.grid(True, alpha=0.3)
plt.yscale('log')
plt.tight_layout()
plt.savefig('soal11_23_operations.png', dpi=100)
plt.close()
print("\nPlot saved: soal11_23_operations.png")
print("\nConclusion: Thomas is O(n) vs Gauss O(n³) — much faster for tridiagonal!")
