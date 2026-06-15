"""
Soal 11.19 - Spectral Condition Number for 10-Dimensional Hilbert Matrix
Determine spectral condition number. How many digits of precision are lost?
"""
import numpy as np

print("Soal 11.19 - Spectral Condition Number of 10D Hilbert Matrix:")
print("="*60)

for n in [5, 10]:
    # Create Hilbert matrix
    H = np.array([[1.0 / (i + j - 1) for j in range(1, n+1)] for i in range(1, n+1)])
    
    cond_spectral = np.linalg.cond(H)  # spectral (2-norm) condition number
    cond_1 = np.linalg.cond(H, 1)     # 1-norm
    cond_inf = np.linalg.cond(H, np.inf)  # inf-norm
    
    digits_lost = np.log10(cond_spectral)
    
    print(f"\n{n}x{n} Hilbert Matrix:")
    print(f"  Spectral condition number: {cond_spectral:.6e}")
    print(f"  1-norm condition number:   {cond_1:.6e}")
    print(f"  inf-norm condition number: {cond_inf:.6e}")
    print(f"  Digits of precision lost:  ~{digits_lost:.1f}")
    print(f"  (With ~15 digits of double precision, ~{max(0, 15 - digits_lost):.1f} digits remain)")

# Solve the 10x10 system where b = row sums
n = 10
H = np.array([[1.0/(i+j-1) for j in range(1,n+1)] for i in range(1,n+1)])
b = np.ones(n)  # each element = 1 -> solution x = all-ones RHS
x = np.linalg.solve(H, H @ np.ones(n))
print(f"\nSolution accuracy for 10x10 Hilbert (b = H @ [1,1,...,1]):")
print(f"  Max error from true [1,1,...,1]: {np.max(np.abs(x - 1)):.2e}")
