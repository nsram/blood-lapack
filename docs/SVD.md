# Thin singular value decomposition · 0.14.0

Use the [Svd service](../lapack/src/svd.blood) for real, square, tall or wide matrices. See the [small example](../README.md#compute-a-thin-svd). This release computes both sets of thin singular vectors and all singular values. The [SVD solve](Rank.md) accepts any of these providers. The original least-squares driver uses pivoted QR.

## Storage and failure behavior

Call `sgesdd` for f32 or `dgesdd` for f64 with `m, n, a, lda, mut values, mut u, ldu, mut vt, ldvt`. Given `k = min(m,n)`, the result satisfies **A = U diag(values) Vᵀ**.

| Argument | Shape | On success |
|---|---|---|
| `a` | m × n | Read-only, including padding |
| `values` | k | Nonnegative, largest first, unused suffix preserved |
| `u` | m × k | Orthonormal columns |
| `vt` | k × n | Orthonormal rows, already transposed |

Use separate outputs. Strides are row lengths in elements. Each nonempty view requires `ld ≥ cols`, at least `(rows−1)*ld + cols` elements and `rows*ld ≤ 2,147,483,647`. No final padding is required. Either zero dimension makes the call a no-op.

The providers check storage and finite input before computing. `NonFinite` reports zero-based input coordinates. `NoConvergence` covers an exhausted Jacobi iteration or positive native INFO. Negative INFO gives `Backend`. `ArithmeticFailure` covers nonfinite results, an unusable rotation or an unsafe rescaling. Returned errors leave all three output buffers unchanged. Memory exhaustion is outside this guarantee.

## Four providers

- **`lapack.SvdRef`** uses [cyclic one-sided Jacobi](../lapack/src/svd_core.blood). It works on the taller orientation and packs each working column contiguously. A sweep rotates pairs of columns toward orthogonality and updates the accumulated right vectors. It never forms the full Gram matrix. Lengths are recomputed after each rotation. A sweep with no correlations above `2 √max(m,n) × eps64` finishes the iteration. The cap is 64 sweeps.
- **`lapack.SvdSimd`** uses the same algorithm with four-lane f64 products, reductions and paired rotations plus scalar tails. All three pure providers use f64 scratch, including for f32 input. They allocate `8(mn + k² + k)` bytes of numeric payload. The leading cost per sweep is proportional to `max(m,n) k²`. None requires external BLAS or LAPACK.
- **`lapack.SvdFast`** uses the same Jacobi pair order, tolerance and four-lane arithmetic as `SvdSimd`. It combines the rotation with three reductions. Read the [0.12.0 study](../experiments/svd/README.md) for time, memory, precision and a comparison with native Jacobi. If a saved dot product cannot safely be used, the ordinary cosine routine handles that pair.
- **`lapack.native.Sys, lapack.native.SvdLive`** calls the platform [GESDD driver](https://www.netlib.org/lapack/explore-html/df/d22/group__gesdd.html) with `JOBZ='S'` at the input precision. The [adapter](../lapack/native/src/svd.blood) packs the input, queries workspace and checks the factors before unpacking. It budgets at least `4k² + 7k` real and `8k` integer work entries. The real workspace alone exceeds LP64 at k = 23,170. Larger vendor queries can further limit a call. [Platform setup](Platforms.md) covers LAPACKE and Accelerate.

### Why the scaling matters

A rotation written as `c*x − (c*t)*y` can leave a rounding residue even when `x = t*y`. The Blood paths use `c*(x − t*y)` and update both vectors from the original pair. An early implementation still failed 815 of 2,250 pure calls on scaled outer products. Near-zero columns could shrink until a rotation underflowed.

The current code chooses a power of two from the peak exponent, targeting a working peak near one. It checks for lost bits before scaling down and can retain the original scale for mixed inputs. It retries risky sums of squares with scaled ratios. A newly rotated column with a subnormal working norm is treated as zero. A subnormal column that already lies orthogonal to the others gets its direction normalized separately. Zero directions receive an orthonormal completion by two projection passes.

These are finite-range safeguards. They do not promise relative accuracy for every tiny singular value or an automatic rank decision. Individual signs, bases in repeated clusters and null-space completions can legitimately differ.

## Tests and independent references

The [grid](../tests/shared/src/svd_grid.blood) uses a limit of `50 × max(m,n) × eps` in the requested precision. Each provider runs **1,445 cases**.

- 20 shapes × 4 spectra × 2 layouts × 2 precisions give 320 cases. Two Householder reflections mix geometric, repeated, rank-deficient and zero spectra. The checker measures relative Frobenius reconstruction, both orthogonality defects divided by √k, and relative spectrum error. For the repeated leading pair it compares both projectors, independent of signs or rotations. It checks input bits, NaN padding and the suffix of the values array.
- Five orders × 25 seeds × nine decimal scales give 1,125 f64 cases. Each starts as an outer product with a known leading singular value. Factors range from 10⁻³⁰⁰ to 10³⁰⁰. The checker removes the scale before squaring, so its own arithmetic stays in range.

The [optional reference test](../tools/svd_reference.py) sends the same input bit patterns to Blood and mpmath 1.3.0. The latter computes reference spectra at 100 decimal digits. See the [recorded comparisons](../evidence/svd-reference.json) for both precisions, five inputs and two Linux native backends.

| f64 input | Relative error in smallest value, scalar | SIMD | OpenBLAS GESDD |
|---|---:|---:|---:|
| Weak column pair from the QR example | 1.10×10⁻¹⁶ | 1.10×10⁻¹⁶ | 5.15×10⁻⁹ |
| 8×8 Hilbert | 1.45×10⁻⁸ | 8.48×10⁻⁹ | 9.15×10⁻⁹ |
| 12×12 Hilbert | 0.91% | 2.56% | 3.83% |

For the rounded f64 Hilbert matrix of order 12 the smallest reference value is about 1.06749×10⁻¹⁶. All three whole-spectrum errors were below 1.1×10⁻¹⁵. A small overall error can therefore coexist with percent-level uncertainty in a weak direction. The reference check enforces a separate relative limit for the weak pair and reports the remaining smallest-value errors as diagnostics.

## Checked column views in 0.14.0

`SvdFast` now passes a column slice and a relative index to each SIMD load and store. This keeps the old arithmetic, lookahead and range fallback. On the tested Linux build the compiler moved the checks out of both packed loops. The [controls](../experiments/simd/svd/README.md) measure each loop separately and repeat the comparison with unrolling disabled. The earlier timings below describe the original fused version.

## Fused Jacobi in 0.12.0

```blood
provide { lapack.SvdFast } {
    lapack.Svd.dgesdd(m,n,a,lda,mut values,mut u,ldu,mut vt,ldvt)?
}
```

The [kernel](../lapack/src/svd_fast.blood) consumes a saved dot only on the next pair in the same row of the sweep. A skipped rotation, a zero column or a new row breaks that chain. Unsafe products of column lengths use the same scaled cosine as `SvdSimd`. An unusable sum of squares triggers the original norm and deflation checks. This preserves the original output and error contract. Bitwise agreement is a regression test for these two providers on a given target. Other algorithms may choose different signs or bases.

The [new tests](../checks/portable/src/svd_fast_tests.blood) include a 9 × 2 matrix with rows [1, 1] and [δ, −δ] separated by seven zero rows. With δ = 10⁻²⁵⁰ the rotated weak column has a representable length and a sum of squares that rounds to zero. A scaled retry retains the direction and the solve returns [1, −1] at cutoff zero. With a second input, both squared lengths overflow and an independent column is the smallest f64 subnormal. The test checks all three singular values.

## Original Linux measurements in 0.5.0

[Results and raw timings](../evidence/svd-linux-x64.json) · AMD EPYC 9V74 · Blood 0.0.28 · Clang 19.1.7 · OpenBLAS 0.3.29 · one requested thread · one pinned logical CPU. Each cell is the median of five round medians in milliseconds. Each process made three warmup calls and 11 timed calls. The five build orders rotated. The public call includes scratch allocation, validation and packing. Data generation and post-call accuracy checks are outside the timer.

| Type | m × n | Scalar | SIMD rotations only | SIMD dots and norms only | Both | Native | Scalar / both | Both / native |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| f32 | 16×16 | 0.0728 | 0.0610 | 0.0580 | 0.0460 | 0.0291 | 1.58× | 1.58× |
| f32 | 128×32 | 1.8505 | 1.5185 | 1.0011 | 0.7351 | 0.1538 | 2.52× | 4.78× |
| f32 | 32×128 | 2.1382 | 1.5952 | 1.3166 | 0.8432 | 0.2152 | 2.54× | 3.92× |
| f32 | 64×64 | 5.8000 | 4.1946 | 3.6544 | 2.4938 | 0.3846 | 2.33× | 6.48× |
| f32 | 128×128 | 53.4079 | 43.1593 | 29.1829 | 21.2148 | 1.7229 | 2.52× | 12.31× |
| f64 | 16×16 | 0.0729 | 0.0601 | 0.0576 | 0.0452 | 0.0360 | 1.61× | 1.26× |
| f64 | 128×32 | 1.7533 | 1.3670 | 1.0281 | 0.7329 | 0.1927 | 2.39× | 3.80× |
| f64 | 32×128 | 2.1717 | 1.9136 | 1.3793 | 0.8812 | 0.2555 | 2.46× | 3.45× |
| f64 | 64×64 | 8.5037 | 4.4545 | 4.8523 | 3.3987 | 0.4898 | 2.50× | 6.94× |
| f64 | 128×128 | 47.7894 | 34.8285 | 32.1730 | 22.6873 | 2.4040 | 2.11× | 9.44× |

The two intermediate builds are temporary controls. The [standalone runner](../tools/svd.py) reverses the rotation switch at exactly two call sites in a scratch copy. Both controls run the full grids. The measured differences include reduction order, possible changes in sweep count and compiler effects. Timing varied on the shared host. At 128×128 f64, the five SIMD round medians spanned 18.23–27.11 ms.

At that size both pure paths recorded three Blood allocations, 263,192 bytes, zero buffer copies and about 1.57 MiB peak process RSS. Native recorded six Blood allocations, 929,840 bytes, zero buffer copies and 6.73 MiB peak RSS. RSS includes setup and loaded libraries. The Blood counters exclude vendor allocations.

## Reproduce

```bash
python3 tools/verify.py --ci --bench --browser
python3 tools/svd.py --fast --rounds 8 > svd-fast.json
python3 tools/svd.py --isolate --rounds 5 > svd-rounds.json
python3 tools/svd_reference.py --fast > reference.json
```

The first command adds Chromium to the standard CI run. Omit `--browser` without Playwright and Chromium. The two timing commands need no extra Python packages. On Linux we used `taskset -c 3` for 0.12.0 and `taskset -c 4` for the original study. Choose an available logical CPU. The reference check requires mpmath. Each standalone SVD script accepts `--portable-only`.

For 0.5.0, Linux passed 31 portable VM tests and 75 release tests including both heap-guard reruns. The separate reference LAPACK run passed all 75 tests and its SVD grids. Both pure grids passed in Chromium via WebAssembly. Clang compiled the Blood-generated Windows x64 and macOS arm64 objects. The Windows bridge linked against the OpenBLAS 0.3.34 import library. The [0.5.0 CI run](https://github.com/nsram/blood-lapack/actions/runs/53025511082) subsequently passed on Linux x64, Windows x64 and Apple Silicon.
