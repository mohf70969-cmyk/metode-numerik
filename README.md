# Numerical Methods for Engineers — Chapter 11: Special Matrices & Gauss-Seidel

Repositori ini berisi implementasi Python untuk **soal 11.1–11.28** dari buku *Numerical Methods for Engineers* (Chapra & Canale).

---

## Daftar Soal & Penjelasan Metode

### 11.1 — Thomas Algorithm (Tridiagonal)
**File:** `soal11_1.py`
Menyelesaikan sistem tridiagonal 3×3 menggunakan algoritma Thomas (forward sweep + back substitution). Kompleksitas O(n), jauh lebih efisien dari eliminasi Gauss O(n³) untuk matriks tridiagonal.

### 11.2 — Invers Matriks via LU Decomposition
**File:** `soal11_2.py`
Menghitung invers matriks menggunakan dekomposisi LU dan vektor satuan (unit vectors). Setiap kolom invers diperoleh dengan menyelesaikan L·U·x = eᵢ.

### 11.3 — Tridiagonal Crank-Nicolson
**File:** `soal11_3.py`
Menyelesaikan sistem tridiagonal 4×4 yang muncul dalam metode Crank-Nicolson untuk persamaan diferensial parsial.

### 11.4 — Validasi Cholesky Decomposition
**File:** `soal11_4.py`
Mengkonfirmasi bahwa `[L][L]ᵀ = [A]` untuk matriks simetris 3×3. Dekomposisi Cholesky hanya berlaku untuk matriks simetris positif definit.

### 11.5 — Cholesky untuk Sistem Simetris
**File:** `soal11_5.py`
Menyelesaikan sistem linear simetris dengan Cholesky decomposition, termasuk forward dan back substitution.

### 11.6 — Cholesky Manual (by Hand)
**File:** `soal11_6.py`
Implementasi manual dekomposisi Cholesky tanpa fungsi bawaan library, sesuai prosedur buku teks.

### 11.7 — Cholesky Matriks Diagonal
**File:** `soal11_7.py`
Untuk matriks diagonal, hasil Cholesky adalah `L = diag(√A₁₁, √A₂₂, ...)`. Memverifikasi konsistensi dengan persamaan (11.3)-(11.4).

### 11.8 — Gauss-Seidel dengan Overrelaxation (λ=1.2)
**File:** `soal11_8.py`
Gauss-Seidel untuk sistem tridiagonal (Prob 11.1) dengan toleransi eₛ=5%. Membandingkan konvergensi tanpa dan dengan overrelaxation λ=1.2.

**Formula overrelaxation:** `xᵢ_new = λ·xᵢ_GS + (1−λ)·xᵢ_old`

### 11.9 — Gauss-Seidel untuk Coupled Reactors
**File:** `soal11_9.py`
Menyelesaikan sistem 3 reaktor coupled dengan Gauss-Seidel (eₛ=5%).

### 11.10 — Jacobi Iteration
**File:** `soal11_10.py`
Iterasi Jacobi (berbeda dari Gauss-Seidel: semua variabel diperbarui secara simultan, bukan sekuensial).

### 11.11 — Gauss-Seidel hingga eₛ < 5%
**File:** `soal11_11.py`
Cek diagonal dominance dan jalankan Gauss-Seidel.

### 11.12 — Gauss-Seidel dengan Relaxation (λ=0.95)
**File:** `soal11_12.py`
Sistem memerlukan penyusunan ulang (rearrangement) untuk memastikan konvergensi. Perbandingan tanpa dan dengan underrelaxation.

### 11.13 — Gauss-Seidel dengan Relaxation (λ=1.2)
**File:** `soal11_13.py`
Sistem 3×3, perlu rearrangement. Overrelaxation λ=1.2 mempercepat konvergensi.

### 11.14 — Gauss-Seidel: Slopes 1 dan −1
**File:** `soal11_14.py`
**Penjelasan deskriptif:** Ketika kemiringan persamaan adalah 1 dan −1, matriks tidak diagonally dominant (|aᵢᵢ| = Σ|aᵢⱼ| off-diagonal). Spectral radius = 1, sehingga Gauss-Seidel **tidak konvergen** atau sangat lambat. Solusinya adalah menggunakan metode langsung (eliminasi Gauss).

### 11.15 — Set yang Tidak Bisa Diselesaikan Gauss-Seidel
**File:** `soal11_15.py`
Identifikasi set persamaan yang divergen dengan Gauss-Seidel berdasarkan:
- Spektral radius ρ(C_GS) ≥ 1 → **DIVERGEN**
- Tidak diagonally dominant → perlu cek lebih lanjut

### 11.16 — Invers & Condition Number (Row-Sum Norm)
**File:** `soal11_16.py`
Menghitung invers matriks dan condition number untuk sistem 3×3 dan 4×4. Condition number tinggi → sistem ill-conditioned.

**Formula:** `cond(A) = ‖A‖ · ‖A⁻¹‖`

### 11.17 — Sistem Nonlinear Simultan
**File:** `soal11_17.py`
Mencari dua pasang solusi (x,y) untuk:
- f(x,y) = 4 − y − 2x² = 0
- g(x,y) = 8 − y² − 4x = 0

Menggunakan `scipy.optimize.fsolve` dan pemetaan basin of attraction.

### 11.18 — Perencanaan Produksi (Sistem Linear)
**File:** `soal11_18.py`
Sistem 3×3 untuk menentukan jumlah transistor, resistor, dan chip komputer berdasarkan ketersediaan material.

### 11.19 — Spectral Condition Number Hilbert Matrix 10D
**File:** `soal11_19.py`
Matriks Hilbert sangat ill-conditioned. Untuk n=10, kondisi number ~10¹³, artinya ~13 digit presisi hilang dari 15 digit double precision.

### 11.20 — Vandermonde Matrix 6D
**File:** `soal11_20.py`
Matriks Vandermonde untuk x={4,2,7,10,3,5}. Condition number dihitung untuk mengukur hilangnya presisi numerik.

### 11.21 — Augmented Identity Matrix [A|I]
**File:** `soal11_21.py`
Ekuivalen MATLAB `[A, eye(n)]` dalam Python/NumPy. Digunakan dalam eliminasi Gauss-Jordan untuk menghitung invers.

### 11.22 — Sistem Persamaan → Bentuk Matriks
**File:** `soal11_22.py`
Menyusun ulang tiga persamaan menjadi bentuk [A]{x}={b} dan menyelesaikannya.

### 11.23 — Perbandingan Jumlah Operasi
**File:** `soal11_23.py`
Plot operasi vs n untuk Gauss Elimination (~2n³/3) vs Thomas Algorithm (~8n). Visualisasi efisiensi metode khusus.

### 11.24 — Program Thomas Algorithm (Duplikasi Example 11.1)
**File:** `soal11_24.py`
Implementasi Thomas algorithm yang user-friendly dengan antarmuka umum, diverifikasi dengan Example 11.1.

### 11.25 — Program Cholesky (Duplikasi Example 11.2)
**File:** `soal11_25.py`
Implementasi lengkap Cholesky decomposition + forward/back substitution, diverifikasi dengan Example 11.2.

### 11.26 — Program Gauss-Seidel (Duplikasi Example 11.3)
**File:** `soal11_26.py`
Implementasi Gauss-Seidel dengan parameter toleransi, relaxation, dan verbose mode.

### 11.27 — Persamaan Diferensial: Mass Balance Kanal
**File:** `soal11_27.py`
Mengkonversi PDE steady-state menjadi sistem linear menggunakan finite difference:
`0 = D·d²c/dx² − U·dc/dx − k·c`
dengan D=2, U=1, k=0.2. Solusi numerik dibandingkan dengan solusi analitik.

### 11.28 — Pentadiagonal System Solver
**File:** `soal11_28.py`
Solver untuk sistem pentadiagonal (bandwidth 5) menggunakan eliminasi Gauss dengan partial pivoting, diuji pada sistem 5×5 dari soal.

---

## Library yang Digunakan

| Library | Kegunaan |
|---------|----------|
| `numpy` | Operasi matriks, LU decomposition, eigenvalues |
| `scipy` | LU decomposition (lu), nonlinear solver (fsolve) |
| `matplotlib` | Plot konvergensi, distribusi konsentrasi, operasi count |
| `sympy` | (opsional) komputasi simbolik |

## Cara Menjalankan

```bash
# Install dependensi
pip install -r requirements.txt

# Jalankan satu soal
python soal11_1.py

# Jalankan semua soal
for i in $(seq 1 28); do
    echo "=== Soal 11.$i ==="
    python soal11_${i}.py
done
```

## Ringkasan Metode Numerik

| Metode | Kompleksitas | Syarat | Keunggulan |
|--------|-------------|--------|------------|
| Eliminasi Gauss | O(n³) | Umum | General purpose |
| Thomas Algorithm | O(n) | Tridiagonal | Sangat cepat |
| Cholesky | O(n³/3) | Simetris + Positif Definit | 2× lebih cepat dari LU |
| Gauss-Seidel | O(k·n²) | Diag. Dominant | Sparse systems |
| Jacobi | O(k·n²) | Diag. Dominant | Parallelizable |

> **k** = jumlah iterasi sampai konvergen

---

*Referensi: Chapra, S.C. & Canale, R.P. — Numerical Methods for Engineers, Chapter 11*
