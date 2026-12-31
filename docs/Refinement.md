# Iterative refinement for LU and Cholesky

Version 0.8.0 · Blood 0.0.28 · 31 December 2026

Use refinement when you want to check how closely each returned column satisfies the original equations and try to improve it. Keep the plain solvers for the fastest solution on the sizes measured here. On an ill-conditioned system, even a tiny backward error can coexist with inaccurate coefficients.

## Choose a solver

The [public functions](../lapack/src/refine.blood) preserve A and B, factor once per precision attempt and reuse that factor for every correction. See the [two-column example](../README.md#refine-a-square-solve).

| Matrix | Calls | Pure provider | Native provider |
|---|---|---|---|
| General, A or Aᵀ | `srefine_lu`, `drefine_lu` | `lapack.LuRef` | `lapack.native.Sys, lapack.native.LuLive` |
| Symmetric positive definite | `srefine_spd`, `drefine_spd` | `lapack.Ref` | `lapack.native.Sys, lapack.native.Live` |

Each call takes `(op, n, nrhs, a, lda, b, ldb, mut x, ldx, [precision,] options)`. LU takes `.NoTrans` or `.Trans`. For Cholesky, replace `op` with `.Lower` or `.Upper`. Only that triangle is read. The opposite triangle and padding may contain NaNs. A is n×n, B and X are n×nrhs. Row strides are in elements. No final row padding is required. Zero order or zero RHS columns returns an empty report without writing X.

| Input and result | Factor and correction solves | Accumulation and stopping | Default tolerance | Max corrections |
|---|---|---|---:|---:|
| f32 | f32 | f64 residual on the rounded f32 iterate | 2⁻²⁴ | 5 |
| f64, `.Double` | f64 | f64 with compensated residual | 2⁻⁵³ | 10 |
| f64, `.Mixed` | Try f32 first | f64 iterate and residual using the original f64 inputs | 2⁻⁵³ | 10 per pass |

Use `lapack.srefine_options()` for f32 and `lapack.drefine_options()` for f64. Only f64 takes a precision argument. For explicit control, pass `lapack.RefineOptions { tolerance: 1e-15, max_steps: 4 }`. Tolerance must be finite and in [0, 1). Zero steps measures the initial solve. Zero tolerance deliberately pursues improvements until exact zero, stagnation or the step limit.

## Read the report

For a candidate x and one right-hand side b, define M as A, Aᵀ or the symmetric matrix implied by the selected triangle. The [Blood loop](../lapack/src/refine_core.blood) measures componentwise backward error as

$$
r=b-Mx,\qquad \mathrm{BERR}=\max_i \frac{|r_i|}{|b_i|+\sum_j |M_{ij}|\,|x_j|}.
$$

A zero numerator and denominator contribute zero. The residual uses `std.f64.fma` to recover the low part of each product and compensated addition to reduce cancellation. Rows with an overflowing denominator or a very small positive denominator are retried in power-of-two units. This is a floating-point estimate. Extreme exponent ranges can still lose low bits. The implementation rejects nonzero products that underflow to zero, unsafe rescaling and nonfinite results.

The correction solves M Δx = r using the saved factor. Accept x + Δx only if BERR strictly improves for that column. Finished columns have zero correction RHS values in subsequent batch solves.

- `report.columns[j]` gives `initial_berr`, `berr`, `steps` and `status` for the **returned pass**. The step count includes a rejected attempt. `.Converged` means BERR met the tolerance. `.Stagnated` means a candidate failed to improve it. `.Limit` means the budget ran out. Inspect every column even when the function returns successfully.
- `report.fallback` records `.None`, `.Range`, `.Factor`, `.Solve`, `.Stagnated` or `.Limit`. A mixed pass restarts the entire batch from the original inputs in f64 if a nonzero value is outside the normal f32 range, a numerical factorization or solve fails, or any column misses its target. For a completed mixed pass that stalled or exhausted its budget, `report.prior` contains the first pass's column histories. Early failures have no complete history. The f64 pass has a fresh budget.
- Errors leave X untouched, including overflow in a later RHS. Invalid spans, nonfinite active inputs and unexpected backend failures are surfaced. A singular f64 LU or failed f64 Cholesky factorization returns the underlying error. A successful low-precision factorization alone cannot certify rank or positive definiteness of the original matrix.

No condition estimate or forward-error bound is returned. The [spectral diagnostics](Rank.md) are available separately. These interfaces use their own stopping policy. They do not reproduce the full [GERFS](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dgerfs.f) or [PORFS](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dporfs.f) contracts.

## What the tests showed

[Linux results and raw timings](../evidence/refine-linux-x64.json) cover the VM, native release, two heap guards, OpenBLAS, a separate reference LAPACK run and Chromium WebAssembly. The [grid](../tests/shared/src/refine_grid.blood) uses 14 orders from 1 to 65, two strides, one and three RHS columns, four storage or orientation choices and three precision policies. It checks input bits, NaN guards, known solutions, independent Frobenius residuals and every column's error history. Each provider passed 672 systems and 1,344 RHS checks.

| Provider and mode | Largest initial BERR | Largest final BERR | Worst relative solution error | RHS columns taking 0 / 1 / 2 corrections |
|---|---:|---:|---:|---:|
| Blood f32 | 2.18×10⁻⁷ | 5.96×10⁻⁸ | 9.54×10⁻⁸ | 286 / 162 / 0 |
| Blood f64 | 8.03×10⁻¹⁶ | 1.11×10⁻¹⁶ | 1.86×10⁻¹⁶ | 136 / 312 / 0 |
| Blood mixed | 2.18×10⁻⁷ | 8.84×10⁻¹⁷ | 1.53×10⁻¹⁶ | 50 / 16 / 382 |
| OpenBLAS f32 | 3.55×10⁻⁷ | 5.96×10⁻⁸ | 9.54×10⁻⁸ | 182 / 266 / 0 |
| OpenBLAS f64 | 4.00×10⁻¹⁶ | 1.11×10⁻¹⁶ | 1.84×10⁻¹⁶ | 186 / 262 / 0 |
| OpenBLAS mixed | 3.55×10⁻⁷ | 1.08×10⁻¹⁶ | 3.09×10⁻¹⁷ | 46 / 12 / 390 |

The initial and final maxima can come from different columns. These systems have exact dyadic inputs and well-conditioned designs. No mixed solve in this grid restarted. The [edge cases](../tests/shared/src/refine_cases.blood) exercise every restart reason, including the positive definite matrix [[1, 1], [1, 1 + 2⁻²⁵]], which loses rank on conversion to f32.

### When convergence hides an inaccurate solution

The [independent checker](../tools/refine_reference.py) supplies only input bits and solve options to Blood. Python solves the rounded systems over exact fractions, reconstructs each returned solution from its bits and recomputes BERR. The reported value must match the exact ratio rounded to f64 within relative tolerance 5×10⁻¹⁴ or absolute tolerance 10⁻³⁰. It also reports the relative infinity-norm error in X. CI checks 74 answers per provider. The [evidence](../evidence/refine-reference.json) includes a separate run with reference LAPACK.

For the 9×9 Hilbert matrix rounded to f64 and a column of ones, the default LU solve met the BERR target immediately. Requesting zero tolerance let the solver try another correction. A second attempted correction failed to improve BERR, so the first correction was retained.

| Factor provider | Policy | Status | BERR | Relative error in X |
|---|---|---|---:|---:|
| Blood | Default f64 | Converged | 6.17×10⁻¹⁷ | 6.53×10⁻⁷ |
| Blood | Zero tolerance | Stagnated | 9.97×10⁻¹⁹ | 4.56×10⁻¹³ |
| OpenBLAS | Default f64 | Converged | 9.67×10⁻¹⁷ | 3.03×10⁻⁶ |
| OpenBLAS | Zero tolerance | Stagnated | 7.99×10⁻¹⁸ | 8.62×10⁻¹² |

Across the 15 f64 cases, zero tolerance improved forward error over the initial solution in nine pure Blood cases and ten OpenBLAS cases. The other answers had unchanged forward error. That small sample cannot guarantee that improving BERR improves X. For both providers, six of the 15 mixed attempts required a restart. The pure mixed Hilbert LU pass still had BERR 3.97×10⁻⁹ after ten corrections. Its retry returned the default f64 result.

## Timing and memory

AMD EPYC 9V74 on Linux x86-64, Blood 0.0.28, one library thread requested, logical CPU 4. Each entry is the median of five process medians in milliseconds. Each process ran three warmups and 11 measurements. All methods preserve their inputs and include factorization. The measured grids cover n = 32, 128 and 256 with one or four RHS columns. The table shows n = 256 and four columns.

| Factor provider | Matrix | Plain f32 | Plain f64 | Refined f32 | Refined f64 | Mixed |
|---|---|---:|---:|---:|---:|---:|
| Blood | LU | 4.854 | 4.386 | 6.085 | 6.702 | 7.306 |
| Blood | SPD | 3.149 | 2.415 | 5.029 | 4.381 | 6.116 |
| OpenBLAS | LU | 0.734 | 1.171 | 3.023 | 3.706 | 3.867 |
| OpenBLAS | SPD | 0.294 | 0.412 | 2.112 | 2.059 | 3.103 |

Plain f64 beat mixed in all 24 provider, matrix, size and RHS comparisons. None of these timings included a restart. In the pure LU row, mixed used nine Blood allocations totaling 824,520 bytes. Refined f64 used eight totaling 1,082,560 bytes. Plain f64 used two totaling 525,328 bytes. Blood's copy counter was zero for all three. Explicit loops still copy active inputs into private buffers. Native library allocations are excluded and process peaks include setup.

The [optional C probe](../tools/probe_refine.c) times LAPACKE [DSGESV](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dsgesv.f) and [DSPOSV](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dsposv.f) on the same dyadic systems. At n = 256 and four RHS columns, OpenBLAS took 0.770 ms and 0.668 ms respectively. Reference LAPACK took 3.664 ms and 2.546 ms. These routines use a normwise criterion and a different retry policy. The probe times packing and unpacking, preallocates the outer buffers and lets LAPACKE manage its internal workspace. The [separate measurements](../evidence/refine-lapacke.json) compare complete drivers. They cannot isolate a language or compiler overhead.

## Reproduce

Use the [platform instructions](Platforms.md). The exact checker needs only Python 3.12 and the same toolchain as the existing tests. Add `--portable-only` to either standalone Python script to skip native libraries.

```bash
python3 tools/verify.py --ci --bench --browser
python3 tools/refine_reference.py
python3 tools/refine.py --rounds 5
```

For the separate POSIX probe, choose an available CPU for `taskset` on Linux. Verify the linked libraries with `ldd` before comparing builds. The probe is outside the Blood package and CI.

```bash
cc -std=c11 -O3 tools/probe_refine.c -llapacke -lm -o /tmp/ir
ldd /tmp/ir
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for run in 1 2 3 4 5
do
  taskset -c 4 /tmp/ir > "ir-$run.jsonl"
done
```
