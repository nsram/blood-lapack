# Symmetric eigenvalue decomposition · 0.14.0

For real symmetric A, compute **A = Q diag(w) Qᵀ** or just the signed eigenvalues w. The [example](../README.md#compute-signed-eigenvalues-and-eigenvectors) gives −1 and 5. The singular values of that same matrix are 5 and 1. The distinction matters when checking positive definiteness or interpreting a negative direction.

## Contract

The [Eigen service](../lapack/src/eigen.blood) offers both precisions. Use `s` for f32 or `d` for f64.

| Methods | Arguments | Result |
|---|---|---|
| `ssyevd`, `dsyevd` | `triangle, n, a, lda, mut values, mut q, ldq` | Ascending eigenvalues and the corresponding orthonormal columns of Q |
| `ssyevd_values`, `dsyevd_values` | `triangle, n, a, lda, mut values` | Ascending eigenvalues without allocating Q |

Only the selected `.Lower` or `.Upper` triangle defines A. The other half may contain NaNs. Input is read-only. Both matrices are row-major, with strides in elements. Supply separate output buffers. Column j of Q starts at element j and has increment ldq. Individual signs and the basis of a repeated eigenspace can vary.

Order zero is a no-op. Otherwise, each matrix needs `ld ≥ n`, `n*ld ≤ 2,147,483,647` and at least `(n−1)*ld+n` elements. The first n entries of the values buffer are used. The providers preserve padding and extra entries. They validate the active triangle and output layout before computation and commit only on success.

`NonFinite` gives the zero-based input location. `ArithmeticFailure` covers unsafe scaling or unrepresentable results. `NoConvergence` covers exhaustion of the Jacobi or QL budget and positive native INFO. Negative INFO gives `Backend`. Storage errors use the existing `lapack.Error` variants. LP64 bounds do not guarantee enough available memory.

## Implementation choices

[Scalar and SIMD Blood](../lapack/src/eigen_core.blood) use two-sided cyclic Jacobi. They store the lower triangle in `n(n+1)/2` f64 elements and, for eigenvectors, accumulate Qᵀ in another `n²` elements. Both use f64 intermediates for f32 inputs. A power-of-two multiplier normalizes the data when this can be done reversibly. Results are sorted by signed value, carrying the vectors with them.

Each step annihilates one off-diagonal entry with an orthogonal similarity transformation. `EigenSimd` applies the [same four-lane rotation as SVD](../lapack/src/jacobi.blood) to contiguous row prefixes and entire rows of Qᵀ. The middle and trailing sections of the stored triangle still contain strided entries. Those updates and scalar tails use ordinary arithmetic. `EigenRef` keeps every operation scalar. All four pure layers run without a BLAS library.

[EigenFast](../lapack/src/eigen_fast.blood) keeps the 64-sweep Jacobi limit, pivot order and stopping rule. It gathers one pivot row in n extra f64 elements after the packed triangle. Groups of up to eight pivots share a pass over later rows. This preserves the sequence of updates to each entry. A [separate check](../tests/shared/src/eigen_fast_compare.blood) compares it bit for bit against `EigenSimd` within each target.

[EigenQl](../lapack/src/eigen_ql.blood) starts with a [symmetric Householder reduction](../lapack/src/eigen_reduce.blood) and uses implicit shifted QL with up to 64n steps. It needs n² + 2n f64 elements for the matrix, diagonal and off-diagonal, plus n² for Qᵀ if requested. On values-only calls it skips forming Q and applying rotations to Q. It uses f64 working precision even for f32. The input checks, reversible power-of-two scaling, final ordering and output commit are shared with Jacobi. Eigenvector signs, bases and rounded eigenvalues can differ.

In 0.14.0 the reduction calls [SYMV and SYR2](../experiments/simd/symmetric/README.md) on trailing views. The QL chase uses [ROT on two rows](../lapack/src/rot.blood) with the sine sign reversed to match its rotation convention. The values-only path skips these rotations. The [compiler study](../experiments/simd/README.md) checks actual SIMD execution and compares output bits with 0.13.0.

[EigenLive](../lapack/native/src/eigen.blood) uses `lapack.native.Sys` and [LAPACK SYEVD](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dsyevd.f). It copies only the chosen input triangle into lower column-major storage. Both work arrays are queried and checked. With vectors, `2n² + 6n + 1` real entries exceed LP64 at n = 32,767. Without vectors, the documented minimum is `2n + 1` for n > 1. The native comparison uses the requested precision and a different algorithm. See [platform setup](Platforms.md).

## Two tests near zero

Take diagonals 1 + δ and 1 − δ with unit off-diagonal, where δ = 2⁻²⁷. The exact determinant is −2⁻⁵⁴. Multiplying the diagonals in f64 rounds to one, erasing the determinant if we then subtract one. On this two-by-two problem, all three Jacobi layers and the tested native SYEVD returned zero for the smaller root. QL used a [compensated determinant](../lapack/src/eigen_ql.blood) divided by the larger root and recovered −2⁻⁵⁵ to rounding. The [test](../checks/portable/src/eigen_ql_tests.blood) checks both jobs.

A larger problem shows the limit of this correction. On the 12×12 Hilbert matrix rounded to f64, the root nearest zero was about 1.06749×10⁻¹⁶. The relative error for that root was 1.38% for Jacobi, 1.98% for native and **183% for QL**. Every provider passed the whole-spectrum check. Rounding in earlier transformations can already exceed the quantity of interest. If a decision depends on a tiny eigenvalue, compare providers and check the original rounded input at higher precision. See the [100-digit study](../experiments/eigen/README.md#accuracy) and [raw results](../experiments/eigen/linux-x64.json).

## The small eigenvalue that a residual missed

For A = [[1, b], [b, 0]] with b = 2⁻⁶⁰, the eigenvalue nearest zero is

$$
\lambda_- = \frac{-2b^2}{1+\sqrt{1+4b^2}} \approx -7.52316384526264\times10^{-37}.
$$

This value is normal in both precisions. Initially the pure solver skipped an off-diagonal entry smaller than epsilon times the larger diagonal magnitude. It returned zero while the global error check still passed. The new stopping test uses the geometric mean of the two absolute diagonal entries. A zero diagonal therefore keeps this rotation active. The implementation allows 64 sweeps. [Regression tests](../tests/shared/src/eigen_cases.blood) check the sign and relative magnitude directly in both modes and precisions.

[Independent results](../evidence/eigen-reference.json) compare each rounded input against mpmath 1.3.0 at 100 decimal digits. All three providers recovered this weak eigenvalue. On the 12×12 Hilbert matrix rounded to f64, the eigenvalue nearest zero had about 1.38% relative error in both pure paths and 1.98% in the tested OpenBLAS build. On the f32 input the nearest eigenvalue of the rounded matrix was negative, while this OpenBLAS build returned a small positive value. The f32 Blood paths use wider arithmetic. These examples illustrate why a sign near numerical zero needs an uncertainty estimate.

## Coverage and reproducibility

For 0.13.0 see the [five-provider experiment](../experiments/eigen/README.md) and [native driver comparison](../experiments/eigen/native.md). Use `python3 tools/eigen.py --fast --rounds 10` and `python3 tools/eigen_reference.py --fast` to include the new layers. The original 0.6.0 results follow for comparison.

### Original 0.6.0 checks

- Each provider ran [1,152 inputs](../tests/shared/src/eigen_grid.blood) in both modes. There are 18 orders, two triangles, two padding choices, two precisions and eight spectrum/scale combinations. Six families use unit scale. The indefinite family also runs at 10⁻³⁰ and 10³⁰ in f32 and 10⁻³⁰⁰ and 10³⁰⁰ in f64.
- The grid checks `AQ − QΛ` and `A − QΛQᵀ` relative to the Frobenius norm of A, `QᵀQ − I` divided by √n, both spectra relative to their prescribed norm and the projector onto the repeated lowest pair. Zero input requires exact zero residuals. The limit is `50 n ε` at the requested precision. The checker removes the input scale before squaring and verifies the ignored triangle, padding and input bits.
- A [separate comparison](../checks/portable/src/eigen_compare.blood) found zero scalar versus SIMD bit differences in 24,984 output elements on Linux x64 and independently in Chromium. This is a within-target diagnostic. It does not establish cross-target identity. The optional reference run compared 1,636 more elements with zero differences.
- Linux passed 41 portable VM tests, all 93 release tests and both heap-guard reruns. Reference LAPACK passed the 93 tests and the eigenvalue grid. The Windows x64 and macOS arm64 Blood objects compiled. The Windows import-library probe resolved 22 bridge exports. Native execution on those systems remains for CI.

## Timings for 0.6.0

[Raw samples and environment](../evidence/eigen-linux-x64.json) · AMD EPYC 9V74 · Blood 0.0.28 · Clang 19.1.7 · OpenBLAS 0.3.29 · one pinned logical CPU. Times are milliseconds per public call. “Vectors” includes eigenvalues. Each cell is the median of six round medians, with three warmups and 11 samples per fresh process. The starting provider rotates and the job order alternates. Setup and reference checks are outside the timer.

| Type | n | Job | Scalar | SIMD | Native | Scalar / SIMD | SIMD / native |
|---|---:|---|---:|---:|---:|---:|---:|
| f32 | 16 | values | 0.0277 | 0.0265 | 0.0088 | 1.05× | 3.02× |
| f32 | 16 | vectors | 0.0385 | 0.0313 | 0.0190 | 1.23× | 1.64× |
| f32 | 64 | values | 1.7960 | 1.6531 | 0.1009 | 1.09× | 16.38× |
| f32 | 64 | vectors | 3.0853 | 1.9683 | 0.2344 | 1.57× | 8.40× |
| f32 | 128 | values | 12.9649 | 12.9205 | 0.5349 | 1.00× | 24.16× |
| f32 | 128 | vectors | 22.3569 | 15.2965 | 0.8486 | 1.46× | 18.03× |
| f64 | 16 | values | 0.0278 | 0.0267 | 0.0104 | 1.04× | 2.56× |
| f64 | 16 | vectors | 0.0388 | 0.0312 | 0.0217 | 1.25× | 1.44× |
| f64 | 64 | values | 1.8877 | 1.7012 | 0.1314 | 1.11× | 12.94× |
| f64 | 64 | vectors | 3.2807 | 2.2418 | 0.3799 | 1.46× | 5.90× |
| f64 | 128 | values | 12.5087 | 10.8281 | 0.6068 | 1.16× | 17.85× |
| f64 | 128 | vectors | 26.0277 | 13.9132 | 1.3714 | 1.87× | 10.15× |

At order 128 in f64, requesting only eigenvalues reduced the pure path from 197,136 Blood heap bytes and two allocations to 66,056 bytes and one allocation. Neither mode recorded a buffer copy. The corresponding native wrapper used 402,996 and 166,948 Blood heap bytes, excluding internal vendor allocations. On this shared machine the six full f64 SIMD medians ranged from 12.02 to 17.35 ms. The f32 values-only result at 128 shows no meaningful speedup.

## Reproduce

```bash
python3 tools/verify.py --ci --bench --browser
python3 tools/eigen.py --rounds 6 > eigen-rounds.json
python3 tools/eigen_reference.py > eigen-reference.json
```

Omit `--browser` to match CI. The standalone scripts support `--portable-only`. The reference check requires mpmath. On Linux, prefix the timing command with `taskset -c 4` to reproduce the recorded affinity when CPU 4 is available. The [maintainer notes](Blood.md) connect this experiment to the SVD and BLAS work.
