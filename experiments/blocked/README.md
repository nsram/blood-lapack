# Blocked Cholesky, LU and QR in blood-lapack 0.4.0

**All blocked factorizations are opt-in.** Use [the scalar and native providers](../../README.md) for the public API. This experiment compares the effects of two Blood GEMM implementations on each blocked algorithm. The workspace and all staged builds use Blood **0.0.28**.

[The LU guide](../../docs/LU.md) covers the pivoted algorithm, tests and timings. The original manual workflow retains its **Cholesky experiment** name. It now runs all three families. See [the QR guide](../../docs/QR.md) and [raw QR timings](qr-linux-x64.json). The Cholesky results at the end of this page are archived 0.2.0 measurements.

## Run

On GitHub, choose **Actions → Cholesky experiment → Run workflow** on the default branch. The [manual workflow](../../.github/workflows/experiment.yml) runs on Linux x86-64, Windows x64 and Apple Silicon. The normal [push and pull request workflow](../../.github/workflows/ci.yml) uses the two standard providers and has no BLAS source download.

To reproduce locally, install Blood 0.0.28, Python 3.10+ and the [native dependencies](../../docs/Platforms.md). Run from the repository root.

```bash
python3 experiments/blocked/compare.py --ci --rounds 4
```

The [runner](compare.py) downloads only `package.blood`, `blas.blood` and `ref.blood` from each pinned BLAS revision. It verifies each file by SHA-256 before compiling in a temporary workspace. To run offline, supply `--release-dir` and `--upstream-dir` pointing to the corresponding `pkg/blas` folders. The runner accepts CRLF checkouts.

- `--ci` checks the native backend, adds VM tests and Linux guards, and retains full measurements. `ci-results/blocked/` holds a Markdown summary, JSON, per-case accuracy and solve CSVs, process statistics, raw samples and command logs.
- `--browser` also exercises both blocked builds in Chromium. It requires Playwright and an installed Chromium or `CHROMIUM_BIN`.
- Without native dependencies, omit `--ci` and use `--no-native --vm --cases`. Use `--out DIR/results.json` for a separate output directory.

## The four builds

| Label | Factorization | Solve |
|---|---|---|
| portable | Scalar `lapack.Ref`, `lapack.LuRef` and `lapack.QrRef` | Pure Blood |
| release | Blocked, [Blood v0.0.28 BLAS](https://github.com/anomalyco/blood/blob/c3b7430d145ebedb7248e0b92a86780d14c8c211/pkg/blas/ref.blood#L439-L508) | Same pure solver |
| upstream | Blocked, [SIMD BLAS](https://github.com/anomalyco/blood/blob/83a3253396092ecf9540ce71c9060b8f1b73ec12/pkg/blas/ref.blood#L249-L624) | Same pure solver |
| accelerated | Native POTRF, GETRF, GEQRF and GEQP3 | Native POTRS, GETRS and GESV, shared least-squares driver over native QR |

Only GEQRF uses blocked QR. GEQP3, ORGQR and ORMQR share the pure reference algorithms across all three pure builds.

The three pure BLAS source files at [the later upstream revision](https://github.com/anomalyco/blood/tree/41ee2e3417e134603e6484ee7db8b1486051d31e/pkg/blas) matched the upstream pin byte for byte. Both [service revisions](https://github.com/anomalyco/blood/blob/83a3253396092ecf9540ce71c9060b8f1b73ec12/pkg/blas/blas.blood#L33-L125) provide SGEMM and DGEMM. Neither exposes SYRK or TRSM. Those kernels live in [lapack.kernels](../../lapack/src/kernels.blood), an internal module whose interface can change.

## Cholesky computation

For n ≤ 16, the [blocked layer](src/blocked.blood) delegates to the scalar factorization. At larger orders, the original validators check the entire input before writing. A logical lower view handles either triangle without reading the opposite half. Each panel has up to 16 columns.

1. Pack the completed row prefixes once. SYRK computes the selected triangle of the panel Gram matrix. GEMM uses the same packed data for the rectangle below the diagonal tile. A contiguous, non-transposed second operand selects upstream's f32×8 or f64×4 SIMD path.
2. Subtract those products and factor the diagonal tile. Recompute every pivot in scalar order. If an off-diagonal update is nonfinite or its magnitude is at most `4 k ε sqrt(|Aii|) ‖prefix_j‖₂`, use scalar subtraction from the start. Here k counts completed columns. The f32 screen adds `4 k × 2⁻¹⁴⁹` for underflow.
3. Transpose the rectangular update into scratch storage. DTRSM solves independent right-hand sides four or eight at a time. Both factor precisions use f64 for these solves and f32 factors round on storage. The f64 path reuses the packed buffer. Scratch space grows linearly with n.

The original factorization and the two blocked versions round differently. The screen cannot guarantee agreement on every nearly singular input. The [boundary tests](checks/src/boundary_tests.blood) cover a negative pivot that an earlier version accepted, its positive neighbor, off-diagonal cancellation, and an SPD matrix that an earlier f32 version rejected when 16 individually underflowing products mattered in aggregate.

The separate POTRS operation accepts either factor orientation. For groups of four or eight RHS columns, pure STRSM widens f32 values to f64 SIMD lanes before multiplying and rounds each solved value once. A [regression test](../../lapack/src/kernels_tests.blood) checks the exact 2⁻⁴⁶ residual in 1 − (1 + 2⁻²³)(1 − 2⁻²³). Scalar tails handle irregular RHS counts.

## Cholesky evidence on Linux x86-64 for 0.2.0

The [measurement file](linux-x64.json) preserves all 6,336 timed calls, summary values, test counts, linked numerical libraries and toolchain identifiers from four rotating rounds. It omits the per-case grids and redundant process statistics retained in CI artifacts. This run used an AMD EPYC 9V74, Clang 19.1.7 and Blood 0.0.28. Debian LAPACKE 3.12.1-6 and OpenBLAS pthread 0.3.29+ds-3 were extracted locally. The installed-package query returned `unavailable`. Package metadata and `ldd` identified the libraries.

Each build passed 744 [factorization checks](../../tests/shared/src/sweep.blood) and 336 [solve checks](../../tests/shared/src/solve_grid.blood). Of the 744, 504 reach the blocked path and 240 use the small-order fallback. Solution error and residual are calculated separately against a known X and B = AX. Both use a relative Frobenius tolerance of `50 n ε`. Tests cover padded rows, short final rows, unread triangles, unchanged factors and validation before mutation. Additional direct comparisons at orders 129 and 257 run in the compiled details program to stay within the VM step budget.

The 33 workspace tests passed on Linux. Each blocked build passed 16 tests in the VM, native release and both guard modes. Chromium passed all 744 factorizations and 336 solves per blocked build. The Linux cross-build produced Windows x64 and macOS arm64 object files for the blocked and native solve programs. The Windows C bridge linked to the pinned OpenBLAS import library. Actual Windows and macOS execution is pending.

### Order 512

| Call | Triangle | Type | Scalar | Blocked release | Blocked upstream | Native |
|---|---|---|---:|---:|---:|---:|
| POTRF | lower | f32 | 25.8589 | 31.5070 | 4.2327 | 2.1064 |
| POTRF | lower | f64 | 24.7342 | 32.3417 | 5.9095 | 3.2524 |
| POTRF | upper | f32 | 67.2235 | 38.2962 | 3.2377 | 1.1118 |
| POTRF | upper | f64 | 152.3885 | 81.8296 | 7.2367 | 2.2744 |
| POTRS × 1 | lower | f32 | 0.4970 | 0.5207 | 0.4810 | 0.1722 |
| POTRS × 1 | lower | f64 | 0.6327 | 0.6419 | 0.6856 | 0.3339 |
| POTRS × 1 | upper | f32 | 0.4169 | 0.5002 | 0.4640 | 0.2169 |
| POTRS × 1 | upper | f64 | 0.6117 | 0.7917 | 0.8430 | 0.3152 |
| POTRS × 8 | lower | f32 | 0.7436 | 0.6018 | 0.6285 | 0.2192 |
| POTRS × 8 | lower | f64 | 0.9554 | 0.6761 | 0.6168 | 0.4553 |
| POTRS × 8 | upper | f32 | 0.6135 | 0.8140 | 0.6523 | 0.3027 |
| POTRS × 8 | upper | f64 | 0.6083 | 0.9745 | 0.6499 | 0.4475 |

Times are milliseconds. The [timer](../../tests/shared/src/timing.blood) measures the validated public routine, including its internal packing and allocations. For POTRS, factorization happens before the timer. Each cell is the median of four process medians with three warmups and 11 measurements per process. POTRS × 8 solves eight columns in one call. All three pure builds share a solver, so differences between their solve timings include normal run variability.

The runner requested one library thread. The command above also used `--browser`, both offline paths and CPU affinity to logical CPU 2. These are shared-host results. Matrix size, storage order, processor and compiler matter. Upper-storage speedups can be large because the scalar implementation reads columns with a long stride. Timing does not gate CI.

Keep the scalar reference available and test both triangle layouts on all three hosts before changing defaults. A useful upstream contribution would be checked TRSM and SYRK methods with independent triangle, transpose, leading-dimension and unused-storage tests.
