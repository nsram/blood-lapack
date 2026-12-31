# Rank, minimum-norm least squares and pseudoinverses

Version 0.7.0 · Blood 0.0.28 · 31 December 2026

## One matrix, two useful answers

Take A = [[1, 1], [0, 1.5×10⁻⁶]] and b = [0, 1.5×10⁻⁶]. The exact solution [−1, 1] relies on the tiny difference between the columns. The second singular value is about 7.5×10⁻⁷ of the first. If that direction is indistinguishable from noise, suppressing it gives a much smaller solution and leaves a small absolute residual. The choice depends on the measurement process.

| Method | Relative cutoff | Rank | Solution, approximately |
|---|---:|---:|---|
| [Blood pivoted QR](QR.md) | 10⁻⁶ | 2 | [−1, 1] |
| Blood SVD, scalar and SIMD | 10⁻⁶ | 1 | [5.625×10⁻¹³, 5.625×10⁻¹³] |
| Native GESDD with the Blood solve | 10⁻⁶ | 1 | [5.625×10⁻¹³, 5.625×10⁻¹³] |
| Native DGELSD | 10⁻⁶ | 1 | [5.625×10⁻¹³, 5.625×10⁻¹³] |
| Native DGELSY | 10⁻⁶ | 1 | [1.125×10⁻¹², 1.125×10⁻¹²] |
| Blood SVD, same factors | 10⁻⁸ | 2 | [−1, 1] |

The QR driver stops at a small diagonal of the pivoted R. [DGELSY](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dgelsy.f) estimates the condition of a leading triangular block. [DGELSD](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dgelsd.f) thresholds singular values. Even two rank-one approximations can keep different directions. Run the [standalone LAPACKE probe](../tools/probe_rank.c) and compare the [100-digit results](../evidence/rank-reference.json). The original QR behavior is unchanged.

## Choosing an interface

For f64, the [README example](../README.md#solve-with-reusable-svd-factors) shows two cutoffs on one factor. Replace the initial `d` with `s` for f32. Tolerances and diagnostics are f64 for both.

| Task | Call | Returns |
|---|---|---|
| Factor m×n A | `dfactor_svd(m,n,a,lda)` | `ThinSvd64` with dimensions, descending `values`, row-major `u` and `vt` |
| Inspect a spectrum or sweep cutoffs | `dspectrum(f.values,rtol)` | `Spectrum` |
| Solve with saved factors | `dsvd_solve(f,nrhs,b,ldb,mut x,ldx,rtol)` | `Spectrum` and n×nrhs X |
| Solve once | `dsvd_least_squares(m,n,nrhs,a,lda,b,ldb,mut x,ldx,rtol)` | Same |
| Form the inverse of the retained matrix | `dsvd_pinv(f,mut p,ldp,rtol)` or `dpinv(m,n,a,lda,mut p,ldp,rtol)` | `Spectrum` and n×m P |

Factorization uses `lapack.SvdRef`, `lapack.SvdSimd` or `lapack.native.Sys, lapack.native.SvdLive`. The factor owns its buffers. Treat them as read-only. Reapplying a factor borrows its storage and requires no provider.

The [spectrum check](../lapack/src/spectrum.blood) accepts a finite, descending, nonnegative array without padding and a finite `0 ≤ rtol < 1`. Keep positive values with `σᵢ / σ₁ > rtol`. Equality is discarded. At zero tolerance keep every positive returned value, including a subnormal whose ratio rounds to zero. Roundoff can turn a mathematically zero singular value into a small positive one. Zero tolerance is a poor default for noisy data.

- `rank` counts retained directions. `min_retained` and `max_discarded` bracket the cutoff, using zero for an empty set.
- `condition2` is `sigma_max / sigma_min` from **all** returned singular values. `rcond2` computes the reciprocal directly. A zero minimum gives +∞ and zero respectively. These describe the computed spectrum, which can misrepresent an extremely small true singular value.
- `retained_condition2` is `sigma_max / min_retained`. In the example it changes from 1 to about 1,333,333 while `condition2` stays at 1,333,333. The empty and all-zero cases return rank zero, infinite conditions and reciprocal zero. The rank-zero solution and pseudoinverse contain zeros.

The [solver](../lapack/src/svd_solve.blood) computes X = Vᵣ diag(1/σᵢ) Uᵣᵀ B. It projects each RHS before dividing by σᵢ, accumulates both reductions with compensation in f64 and avoids forming normal equations. The explicit pseudoinverse uses the columns of Uᵣ directly. If a positive singular value is discarded, X minimizes the residual with minimum norm for the **truncated matrix** Aᵣ. Similarly P = Aᵣ⁺ and APA = Aᵣ. The full-rank system can have a different exact solution.

B has m rows. All leading dimensions are row strides in elements. Padding after the last row is optional. A, B and factors are read-only. The Blood drivers stage outputs and check for nonfinite results before committing active entries. A zero-column B still returns rank. Extremely mixed scales, overflow or lost precision in intermediate reductions can limit accuracy. In particular a solve with A = B = [2⁻¹⁰⁷⁴] gives one, while materializing the f64 pseudoinverse fails with `ArithmeticFailure`. The tests cover this distinction and rejection of invalid inputs before writes.

## Comparing directly with LAPACK

Use the `lapack.Gelsd` service when the caller needs only X and rank. `lapack.GelsdRef` delegates to the selected SVD and the common Blood solver. The [native driver](../lapack/native/src/gelsd.blood) invokes GELSD itself.

```blood
let a = [1.0f64,1.0,0.0,1.5e-6]
let b = [0.0f64,1.5e-6]
let x = [0.0f64,0.0]
let rank = provide { lapack.native.Sys, lapack.native.GelsdLive } {
    lapack.Gelsd.dgelsd(2,2,1,a,2,b,1,mut x,1,1e-6)?
}
```

GELSD overwrites private column-major copies. The binding checks LP64 dimensions, reserves workspace headroom, queries the provider and bounds integer work using the bit length of min(m,n). For zero RHS columns it requests rank with a single zero column. Native SGELSD casts `rtol` to f32 and rejects a positive cutoff that rounds to zero or one. A vendor's internal floor, singular value errors and rounding near a cutoff can change rank. For a fixed policy across providers, inspect their spectra with the same Blood driver. Exact agreement at a boundary is still sensitive to computed singular values.

## Validation

[Linux evidence](../evidence/rank-linux-x64.json) covers the release build, both heap guard modes, the Blood VM, reference LAPACK and Chromium WebAssembly. The two portable Wasm grids had the same accuracy summaries as their Linux counterparts. Each of four paths solved the [same 224 systems as QR](../tests/shared/src/fit_grid.blood), spanning full and deficient rank, tall, square and wide shapes, one or four RHS columns and both contiguous and padded storage. Each of the three factor providers also produced 112 [pseudoinverses](../tests/shared/src/pinv_grid.blood). The exact designs have repeated columns and rows with known minimum-norm solutions and, where possible, a known orthogonal residual.

| Linux path | Worst f32 solution error | Worst f64 solution error | Worst f64 stationarity | Worst f64 Penrose residual |
|---|---:|---:|---:|---:|
| Scalar Blood | 7.68×10⁻⁸ | 5.82×10⁻¹⁵ | 9.56×10⁻¹⁶ | 4.19×10⁻¹⁵ |
| SIMD Blood | 7.68×10⁻⁸ | 5.70×10⁻¹⁵ | 1.15×10⁻¹⁵ | 4.21×10⁻¹⁵ |
| OpenBLAS GESDD + Blood | 9.62×10⁻⁷ | 3.79×10⁻¹⁵ | 1.63×10⁻¹⁵ | 4.55×10⁻¹⁵ |
| OpenBLAS GELSD | 1.30×10⁻⁶ | 3.87×10⁻¹⁵ | 1.66×10⁻¹⁵ | — |

Use relative Frobenius errors for X, APA versus A, PAP versus P, symmetry of AP and PA, and PB versus the known solution. Stationarity measures ‖Aᵀ(AX−B)‖ / (‖A‖ ‖B‖). The limit is 50 × max(m,n) × machine epsilon. The grid checks rank separately and verifies padding and input bits. Only exact null directions are dropped on these designs.

### Independent checks

The [100-digit script](../tools/rank_reference.py) passes rounded input bits to Blood and computes a separate `mpmath.svd_r` reference. All 64 solve comparisons and 48 inverse comparisons passed across eight matrices, two precisions and the applicable paths on Linux with OpenBLAS. The two native paths also passed using reference LAPACK. For the solve, the check scales the error by ‖P‖ ‖B‖ and also reports it relative to ‖X‖. A zero denominator uses absolute error. The acceptance bound is the smaller of 0.01 and 50 × max(m,n) × machine epsilon × the retained condition number, using one for the zero case. The bound serves as a test threshold for these eight cases.

The [NIST check](../tools/nist.py) uses only the four external StRD models described in the [QR guide](QR.md#independent-nist-data). It compares coefficients and residuals with the published certificates. The [measurements](../evidence/rank-nist.json) preserve failed checks. These thresholds are project choices.

| Raw f64 inputs | Blood QR | Native QR | Scalar SVD | SIMD SVD | GESDD + Blood | GELSD |
|---|---:|---:|---:|---:|---:|---:|
| Norris | Pass | Pass | Pass | Pass | Pass | Pass |
| Pontius | Pass | Pass | Pass | Pass | Coefficients | Coefficients |
| Longley | Pass | Pass | Pass | Pass | Pass | Pass |
| Wampler2 | Pass | Pass | Pass | Pass | Residual | Pass |

Both Linux library configurations gave 21/24 passes. On Pontius, worst relative coefficient errors for the two native SVD paths were about 4.82×10⁻⁷ with OpenBLAS and 5.81×10⁻⁷ with reference LAPACK against a limit of 10⁻⁷. On Wampler2, the GESDD-based relative residual was 1.86×10⁻¹² and 3.99×10⁻¹² respectively against 10⁻¹². These results alone cannot identify a vendor defect.

With `--scale-columns` the harness divides each column by the smallest power of two at least as large as its largest absolute entry, with a floor of one. It restores coefficient units and computes residuals against the original A. The same thresholds then gave 24/24 passes with each library. These models have full column rank. In a deficient system, column scaling can change both the rank decision and the norm being minimized. The library leaves the choice to the caller.

### Cost of a fresh solve and of reuse

[Four rounds](../evidence/rank-linux-x64.json) on an AMD EPYC 9V74 with one library thread requested. Each cell is the median of four process medians, in microseconds for f64 and four RHS columns. Each process took 11 measurements after three warmups. Rank is three quarters of the smaller dimension. The 3,696 samples include f32 and one RHS as well.

| Shape | Scalar solve | SIMD solve | GESDD + Blood | GELSD | Reuse SIMD factors |
|---|---:|---:|---:|---:|---:|
| 32×16 | 412.12 | 231.44 | 42.41 | 35.18 | 3.92 |
| 64×64 | 14,535.74 | 7,751.13 | 359.91 | 261.57 | 37.28 |
| 32×64 | 3,404.95 | 1,720.83 | 170.62 | 116.03 | 13.29 |

The first four columns of timings include factorization. Reuse times only the shared Blood solve on an existing factor. At 64×64 the pure paths used eight Blood allocations for a fresh solve and two for reuse. The latter requested 2,448 bytes and recorded zero buffer copies. Native library allocations are outside Blood's counters. Peak process RSS includes setup. Hardware, library, shape, conditioning and Jacobi convergence can all affect these ratios.

## Reproduce

Use the [platform setup](Platforms.md). Optional independent checks require mpmath 1.3.0 and the external NIST files. The raw comparison exits nonzero when any check misses a threshold. It is separate from the offline CI gates.

```bash
python3 tools/verify.py --ci --bench --browser
python3 tools/rank.py --rounds 4
python3 tools/rank_reference.py
cc -std=c11 tools/probe_rank.c -llapacke -o /tmp/probe-rank
/tmp/probe-rank
```

After [downloading the four data files](QR.md#independent-nist-data), run the following commands separately.

```bash
python3 tools/nist.py /tmp/lapack-nist --svd --portable-only
python3 tools/nist.py /tmp/lapack-nist --svd
python3 tools/nist.py /tmp/lapack-nist --svd --scale-columns
```
