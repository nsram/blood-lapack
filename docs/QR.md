# QR and least squares

## Contract

The [Qr service](../lapack/src/qr.blood) takes real row-major matrices with element strides. Prefix the routine with `s` for f32 or `d` for f64. Choose `lapack.QrRef` or `lapack.native.Sys, lapack.native.QrLive`. The [optional experiment](../experiments/blocked/README.md) adds `blas.Ref, lapack.blocked.QrBlocked`.

| Operation | Arguments after the prefix and name | Result |
|---|---|---|
| GEQRF | `m, n, mut a, lda, mut tau` | A = QR, with R on and above the diagonal, reflector tails below it |
| GEQP3 | `m, n, mut a, lda, mut jpvt, mut tau` | A[:, jpvt] = QR. Initially set all n i32 markers to zero for free pivoting |
| ORGQR | `m, n, k, mut a, lda, tau` | Replace the packed matrix by the first n columns of Q for m ≥ n ≥ k |
| ORMQR | `side, op, m, n, k, a, lda, tau, mut c, ldc` | Multiply m × n C by Q or Qᵀ on the left or right using k reflectors |

GEQP3 moves columns marked by nonzero input entries to the front in input order. The returned indices identify **zero-based original columns**. Reset the markers before reuse. Equal norms can produce different valid permutations. LU pivots are a separate, one-based row-swap convention.

For nonempty matrices, require `ld >= cols`, a span of at least `(rows−1)*ld+cols` and `rows*ld <= 2,147,483,647`. Padding remains untouched. Factorization uses `min(m,n)` tau entries. Empty factorizations return without modifying output. A reflector has the form H = I − τvvᵀ, with an implicit one at its leading index. Q = H₁…Hₖ. For ORMQR the reflector order is m on the left and n on the right. Supplying zero reflectors gives the identity. ORGQR and ORMQR ignore R and inactive tails. Copy a factor before ORGQR if R is still needed.

The [reference implementation](../lapack/src/qr_core.blood) uses scaled column norms and normalized reflector construction. It accumulates f32 updates in f64 and recomputes trailing norms after each pivot. The [native layer](../lapack/native/src/qr.blood) queries the vendor workspace, checks LP64 lengths and packs column-major buffers. General QR needs no Cholesky symmetry assumption.

## Single-thread QR

The [QrPanel provider](../lapack/src/qr_panel.blood) in 0.11.0 uses the [same scalar reflector construction](../lapack/src/qr_core.blood) as QrRef. The [row updates](../lapack/src/qr_ordered.blood) process independent columns together while preserving the order of each dot product. They validate finite inputs before writing, check the completed factor for nonfinite entries and retain the existing range checks. The contents of output buffers after an arithmetic failure may differ. Discard those buffers.

For GEQP3, fresh f64 sums of squares screen out smaller columns before the scaled norm calculation. Close contenders are evaluated in original scan order. Screening is disabled for extreme sums, fewer than four remaining columns or more than 65,536 remaining rows. The [QR study](../experiments/qr/README.md) gives the thresholds and evidence. The screen is internal to pivot selection. The caller's rank cutoff remains independent. QrPanel shares ORGQR and ORMQR with QrRef.

## Least squares and the rank decision

The [driver](../lapack/src/least_squares.blood) takes `m, n, nrhs, a, lda, b, ldb, mut x, ldx, rtol`. A and B are read-only. The n × nrhs output X uses the original column order. The return value is the selected rank. See the [line fit](../README.md#fit-a-line-with-qr).

Choose a finite `0 ≤ rtol < 1`. Starting with the leading diagonal of pivoted R, retain columns until the first `|Rii| / |R00| ≤ rtol`. A zero first pivot gives rank zero. A tolerance of zero tests for exact zeros. This rule depends on column scaling.

The driver applies Qᵀ to B without forming Q. At full column rank it solves an upper triangular system. Otherwise it factors the transpose of the retained rows of R, solves a smaller triangular system and rotates a zero-padded solution back. This gives the minimum-norm solution of the retained system. Two identical columns with response twice either column give [1, 1]. Small directions discarded by the cutoff can change the residual.

**A measured difference from [DGELSY](https://www.netlib.org/lapack/explore-html/dc/d8b/group__gelsy_ga6d1d46ead18df76e993cd4eda6dc1bbb.html).** For A = [[1, 1], [0, 1.5×10⁻⁶]], B = [0, 1.5×10⁻⁶] and tolerance 10⁻⁶, both Blood drivers selected rank two with X ≈ [−1, 1]. Direct DGELSY selected rank one on both Linux libraries. GELSY uses a condition estimate. The current diagonal rule is simpler and can retain a poorly conditioned direction. The native provider supplies QR operations and shares the Blood rank rule. Version 0.7.0 adds a [spectral cutoff](Rank.md) that selects rank one for this example. Its coefficients differ from those of GELSY even at the same rank.

## Verified accuracy

The [QR grid](../tests/shared/src/qr_grid.blood) checks 328 cases per provider. It independently multiplies the stored reflectors into a full Q in f64, verifies reconstruction and orthogonality, checks the trailing pivot norms, compares thin Q and tests both sides and both transpose choices. The [fit grid](../tests/shared/src/fit_grid.blood) covers 224 fits per provider. It repeats columns so the known solution lies in the row space and adds opposite residuals to repeated rows. It checks rank, solution error and ‖Aᵀ(AX−B)‖ / (‖A‖ ‖B‖). Grids use relative Frobenius limits of 50 × max(m,n) × machine epsilon. These limits apply to the generated cases.

The [0.11.0 comparison](../tests/shared/src/qr_compare.blood) repeats both grids with QrPanel and QrRef and compares all 595,728 stored slots, including padding and guards. It also verifies matching rank decisions. [Edge cases](../checks/portable/src/qr_panel_tests.blood) exercise ties, fixed columns, cancellation, scaling, overflow protection, tiny residuals and two larger rectangular inputs.

**Historical 0.4.0 run.** Linux x86-64 passed 60/60 release tests on OpenBLAS and on reference LAPACK, 23/23 portable VM tests and both heap guards with OpenBLAS. Both blocked builds passed 29/29 in native release, VM and both guard modes. The QR and fit grids also ran in Chromium for all three pure configurations. Linux cross-compilation produced 37 native-provider and 38 blocked-provider objects per target. The Windows bridge resolved 18 symbols against the OpenBLAS 0.3.34 import library. Windows x64 and macOS arm64 need native runs for 0.4.0.

### Independent NIST data

[Raw results and input hashes](../evidence/qr-nist.json) cover four [NIST StRD linear least-squares datasets](https://www.itl.nist.gov/div898/strd/lls/lls.shtml). The [optional check](../tools/nist.py) passes only observations to Blood. Blood constructs the design, fits in f64 with `rtol = 10⁻¹⁵` and computes the residual sum of squares. Python compares those results with the certificates. The data files are external.

| Dataset | Rank | Worst relative coefficient error, pure | Native QR |
|---|---:|---:|---:|
| Norris | 2 | 3.07×10⁻¹³ | 2.05×10⁻¹³ |
| Pontius | 3 | 6.78×10⁻¹³ | 1.40×10⁻¹⁴ |
| Longley | 7 | 1.46×10⁻¹¹ | 1.21×10⁻¹¹ |
| Wampler2 | 6 | 2.37×10⁻¹³ | 8.34×10⁻¹⁴ |

The project requires full rank on these four cases, relative coefficient error ≤ 10⁻⁷ and relative RSS error ≤ 10⁻⁸. Wampler2 has certified zero RSS, so its check uses ‖AX−B‖/‖B‖ ≤ 10⁻¹². This is a four-case check of coefficients and residuals. It does not cover inference or all StRD examples.

```bash
mkdir -p /tmp/lapack-nist
for name in Norris Pontius Longley Wampler2; do
  curl -fsSL "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/$name.dat" -o "/tmp/lapack-nist/$name.dat"
done
python3 tools/nist.py /tmp/lapack-nist --qr-panel
```

The [0.11.0 NIST rerun](../experiments/qr/linux-x64.json) used the same four file hashes. All four fits passed with QrRef, QrPanel and native QR. QrPanel matched every reported scalar coefficient, rank and residual. The largest relative coefficient error for QrPanel was 1.46 × 10⁻¹¹ on Longley.

### Range limits

The [C probe](../tools/probe_qr_range.c) bypasses Blood. With Debian LAPACKE 3.12.1-6, both OpenBLAS pthread 0.3.29+ds-3 and reference LAPACK 3.12.1 returned INFO = 0, zero tail and infinite τ for [10³⁰⁸, 10³⁰⁸] in double precision and [2×10³⁸, 2×10³⁸] in single precision. The correct tail is √2−1 and τ is 1+1/√2. The intermediate difference between the first element and the new diagonal can overflow even though the norm is finite.

When any active magnitude exceeds the largest finite value divided by 2²⁰, the providers divide the input by 2²⁰ and check that each value round-trips exactly. They restore the scale of R alone or the full ORMQR output. An unsafe reduction or unrepresentable result gives `ArithmeticFailure`. Discard working buffers after a numerical failure. This safeguard covers the observed inputs and can reject mixed-scale problems.

## Earlier blocked GEQRF experiment

[QrBlocked](../experiments/blocked/src/qr.blood) factors 16-column panels. Let V hold their reflector vectors and D the diagonal of tau. With C the trailing matrix, compute G = VᵀV and solve (I + D strictlyLower(G)) W = D Vᵀ C. Update C ← C − VW. Blood BLAS supplies two GEMMs. Local SYRK forms G and unit TRSM solves for W. GEQP3, ORGQR and ORMQR share the pure reference path.

Historical 0.4.0 medians in milliseconds for square matrices on Linux x86-64.

| Call | Order | Type | Scalar | Release BLAS | SIMD BLAS | Native | Scalar / SIMD |
|---|---:|---|---:|---:|---:|---:|---:|
| GEQRF | 256 | f32 | 8.5710 | 13.1577 | 2.1528 | 0.9864 | 3.98× |
| GEQRF | 256 | f64 | 8.3676 | 16.1285 | 2.9868 | 1.7216 | 2.80× |
| GEQRF | 512 | f32 | 72.2180 | 123.6130 | 13.5461 | 6.6571 | 5.33× |
| GEQRF | 512 | f64 | 71.9747 | 223.8313 | 25.3699 | 13.5358 | 2.84× |
| GEQP3 | 256 | f32 | 19.2423 | 21.8104 | 22.3346 | 1.1712 | shared path |
| GEQP3 | 256 | f64 | 19.9639 | 22.5123 | 21.6941 | 2.2838 | shared path |

The [Linux evidence](../experiments/blocked/qr-linux-x64.json) includes all 2,112 QR timing samples. Each cell is the median of four process medians with rotating provider order, three warmups and 11 samples each. Validation, native packing and internal allocations are timed. Input copies and final correctness checks are outside the timer. One library thread was requested on an AMD EPYC 9V74 with CPU affinity to logical CPU 5. Shared-host variability matters. See [reproduction instructions](../experiments/blocked/README.md).
