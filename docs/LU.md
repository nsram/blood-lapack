# Partial-pivoting LU in blood-lapack

Use [`lapack.Lu`](../lapack/src/lu.blood) for dense, general real matrices in single or double precision. The Cholesky interface remains independent. Choose a provider at the call site.

| Provider | Use | Implementation |
|---|---|---|
| `lapack.LuRef` | Portable reference | In-place scalar factorization and shared pure Blood triangular solves |
| `lapack.LuPanel` | Portable single-thread LU | 32-column panels, packed SIMD updates, scalar-order arithmetic |
| `lapack.native.Sys, lapack.native.LuLive` | Native applications | LAPACKE or Apple Accelerate, with layout conversion included |
| `blas.Ref, lapack.blocked.LuBlocked` | [Optional benchmark workspace](../experiments/blocked/README.md) | 16-column panels, pure Blood TRSM and Blood BLAS GEMM |

For a solve with per-column backward errors and an optional mixed-precision factor, see [iterative refinement](Refinement.md). Both orientations use this same LU service.

## Factor once, solve twice

```blood
let a = [0.0f64, 2.0, 1.0, 3.0]
let piv = [0i32, 0]
let b = [4.0f64, 7.0]
let c = [2.0f64, 8.0]
provide { lapack.LuRef } {
    lapack.Lu.dgetrf(2, 2, mut a, 2, mut piv)?
    lapack.Lu.dgetrs(.NoTrans, 2, 1, a, 2, piv, mut b, 1)?
    lapack.Lu.dgetrs(.Trans, 2, 1, a, 2, piv, mut c, 1)?
}
// piv = [2, 2]. Both b and c now hold [1, 2].
```

Use `sgesv` or `dgesv` for a single normal solve that also stores the factor. The [README](../README.md) gives an example. The signatures follow the real LAPACK [GETRF](https://www.netlib.org/lapack/explore-html/db/d04/group__getrf_gaea332d65e208d833716b405ea2a1ab69.html), [GETRS](https://www.netlib.org/lapack/explore-html/df/d36/group__getrs_gaacd7a8465c8cc0e4e8b88ba4b453630c.html) and [GESV](https://www.netlib.org/lapack/explore-html/d8/da6/group__gesv_ga831ce6a40e7fd16295752d18aed2d541.html) operations with row-major Blood slices and typed failures.

## Storage and errors

- For a nonempty m × n matrix, pass `lda >= n` in elements and a slice with at least `(m−1)*lda + n` entries. The same rule applies to the n × nrhs right-hand side. Each product of row count and stride must fit a signed 32-bit integer. Padding is ignored and preserved.
- GETRF accepts a rectangular matrix. Set `k = min(m,n)` and supply at least k pivot entries of type `i32`. At zero-based step i, exchange row i with row `piv[i]−1`. Applying these swaps in order to the original A yields L U. The pivot array records successive swaps, so repeated indices are valid.
- The strict lower part stores the multipliers of the m × k unit lower trapezoid L. The upper part including the diagonal stores the k × n upper trapezoid U. GETRS reads this factor and the pivots without modifying them. It solves A X = B or Aᵀ X = B and overwrites B with X. The transpose solve reverses the swaps at the end.
- Empty matrices and GETRS with no RHS are no-ops. GESV with no RHS still factors A. Active inputs must be finite. Invalid layouts, nonfinite inputs and invalid pivot values fail before writing. `InvalidPivot` uses a one-based step. Nonfinite input coordinates are zero-based.
- `Singular { pivot }` gives the one-based index of the first exact zero on the computed U diagonal. GETRF completes subsequent steps for a singular matrix. GESV leaves B untouched on singularity. Discard results after an arithmetic or unexpected backend error. A successful solve conveys no condition estimate.

## Implementation and numerical limits

The [reference panel](../lapack/src/lu_core.blood) chooses the first largest absolute entry in the remaining column and swaps entire active rows. It divides each multiplier directly by the pivot to handle tiny values. The f32 panel updates in f32. The triangular solves accumulate f32 products in f64. For four or more adjacent RHS columns, both unit and non-unit left solves with unit scale use four f64 SIMD lanes at a time and scalar tails. A unit solve ignores the stored diagonal.

The [LuPanel provider](../lapack/src/lu_panel.blood) in 0.10.0 uses the scalar path when k ≤ 32. Above that point, the scalar panel factors 32 columns at a time and applies each row interchange across the entire active matrix. A strip of up to 32 trailing columns is solved from the top down. A completed upper row enters the packed buffer only if its pivot is nonzero. Lower rows use those same packed rows to update the remaining matrix. The final panel on a wide matrix may have only the upper solve left.

A strip holds 32 × 32 values plus one 32-value row and 32 indices. The scratch size is independent of the matrix dimensions. Only live columns are copied from and returned to the input. GETRS is shared with LuRef and GESV changes only the factorization. See [measurements, the pivot example and the storage checks](../experiments/lu/README.md).

The [blocked provider](../experiments/blocked/src/lu.blood) uses the scalar factorization when k ≤ 16. Larger inputs need two reusable panels totaling `16*(m+n)` elements. It solves L₁₁ U₁₂ = A₁₂ and updates A₂₂ ← A₂₂ − L₂₁ U₁₂ with GEMM. A wide final panel can still require the triangular solve. The two pinned BLAS revisions differ in GEMM. The newer one supports contiguous SIMD products. The triangular solves live in [this package](../lapack/src/kernels.blood).

The [native layer](../lapack/native/src/lu.blood) packs general matrices into column-major scratch buffers, including the read-only factor for GETRS. These copies are deliberate. The Cholesky transpose shortcut depends on symmetry. The vendor performs the numerical work, with no scalar fallback.

### Subnormal pivots

The [standalone probe](../tools/probe_subnormal.c) exercises the underlying LAPACKE directly. Run it on a Linux host with LAPACKE installed. It exits with status 1 if a result or status differs from the expected value.

```bash
cc -std=c11 tools/probe_subnormal.c -llapacke -o /tmp/probe-lu
ldd /tmp/probe-lu | grep -E 'lapack|blas'
OPENBLAS_NUM_THREADS=1 /tmp/probe-lu
```

With the same Debian LAPACKE 3.12.1-6 and one requested thread, the following results were observed on Linux x86-64. Every call reported `INFO=0`.

| Direct call | Reference LAPACK 3.12.1 | OpenBLAS pthread 0.3.29+ds-3 |
|---|---:|---:|
| SGETRF, L₂₁ | 0.5 | 1.40129846e−45 |
| DGETRF, L₂₁ | 0.5 | 4.9406564584124654e−324 |
| DGESV, X | [1, 0.5] | [1, 1] |

For GETRF the column consists of twice the smallest positive subnormal and that subnormal. The exact multiplier is 0.5. The solve uses A = [[2t, 0], [t, 2t]], B = [2t, 2t] with t the smallest positive f64 subnormal. These observations apply to the tested builds.

On a nonzero subnormal U diagonal, the native provider repeats GETRF or GESV from the original buffers after multiplying A and any RHS by 2²³ for f32 or 2⁵² for f64. It restores U to the original scale. The multipliers in L stay unchanged. GETRS scales only U and B. Unsafe scaling can return `ArithmeticFailure` even for a mathematically solvable system with extreme dynamic range. This safeguard addresses the observed failure mode. It cannot detect every underflow, ill-conditioned input or rounded zero pivot.

## Verification

The [grid](../tests/shared/src/lu_grid.blood) generates nonsymmetric matrices with a rotated dominant diagonal to force cross-panel swaps. Each precision uses tight and padded strides. The 108 GETRF records cover 15 square, 6 tall and 6 wide shapes. The 540 solve records cover all 15 square orders with 1, 3 or 8 right-hand sides for each of GETRS, transposed GETRS and GESV.

The checker independently replays the swaps, forms L U, verifies untouched padding and pivot sentinels and tests immutable inputs. It constructs B from a known X with exactly representable dyadic values. Relative Frobenius errors for reconstruction, the solve residual and the recovered X must each be finite and at most `50 × max(m,n) × machine epsilon`. These are well-conditioned test problems. [Separate tests](../tests/shared/src/lu_cases.blood) exercise noncommuting pivots, singular panels, validation, empty dimensions, a one-ulp perturbation, subnormals and overflow.

The [direct comparison](../tests/shared/src/lu_compare.blood) repeats each case with LuRef and LuPanel. It compares every stored bit of the factors and solutions and every pivot, including padding and guard slots. The [panel tests](../checks/portable/src/lu_panel_tests.blood) also cover dense rectangular matrices, an exact tie, a singular panel followed by a swap, subnormal division and overflow in the last strip. The scalar match is an extra check alongside the reconstruction and solve tests.

### Historical results for 0.3.0

Linux passed 44/44 workspace tests with OpenBLAS and again with reference LAPACK. Both heap guards passed with OpenBLAS. The portable VM suite passed 15/15 and the kernel VM suite passed 7/7. Each blocked build passed 21/21 in the VM, release and both heap guards. The full LU grid passed for all four benchmark configurations, for reference LAPACK and for all three pure configurations in Chromium.

Cross-compilation produced 35 native-provider and 39 blocked-provider Blood objects per target for Windows x64 and macOS arm64. The Windows C bridge linked against the OpenBLAS 0.3.34 import library. Both targets still need native execution on their own hosts. The Apple SDK and Accelerate link have not been tested here.

## Historical 0.3.0 timings on Linux x86-64

The [measurements](../experiments/blocked/lu-linux-x64.json) include 4,224 LU timing samples, summaries for all three sizes, environment details and a separate unit-diagonal kernel comparison. The run used Blood 0.0.28, Clang 19.1.7 and an AMD EPYC 9V74 with affinity to logical CPU 4. The native library was OpenBLAS pthread 0.3.29+ds-3 with one thread requested. The system package query reported unavailable because the packages were extracted locally. The local_test_commit field identifies the local test build before documentation edits.

At order 512 the upstream SIMD BLAS build factored the matrix 5.78× faster in f32 and 3.41× faster in f64 than the scalar panel. Native GETRF was fastest. Blocking with the release BLAS slowed GETRF in both precisions. Keep the blocked provider opt-in.

Times below are milliseconds at order 512 with eight RHS columns for solves. Each entry is the median of four process medians, rotating provider order, with three warmups and 11 timed calls per process.

| Call | Type | Scalar panel | Blocked release | Blocked upstream | Native |
|---|---|---:|---:|---:|---:|
| GETRF | f32 | 34.2673 | 45.0477 | 5.9323 | 3.7480 |
| GETRF | f64 | 38.5119 | 50.9609 | 11.3074 | 7.6403 |
| GETRS | f32 | 0.9822 | 1.0017 | 0.9356 | 1.1505 |
| GETRS | f64 | 1.2209 | 0.8894 | 0.8981 | 1.7015 |
| GETRSᵀ | f32 | 1.1533 | 1.1125 | 0.8906 | 1.0797 |
| GETRSᵀ | f64 | 1.3699 | 1.1740 | 0.9178 | 1.8976 |
| GESV | f32 | 44.8349 | 44.4952 | 6.1409 | 4.6215 |
| GESV | f64 | 41.4490 | 47.1154 | 11.2179 | 7.2901 |

In a separate six-pair comparison on logical CPU 5, the unit-diagonal SIMD change sped up the pure GETRS call by 2.27–2.66× at orders 256 and 512 with eight right-hand sides, across normal and transposed solves and both precisions. Replacing only `lapack/src/kernels.blood` with its pre-change version produced byte-identical JSON for the 648-case grid. These are shared-host observations. They do not predict speedups on other processors or for a single RHS.

The [timing harness](../tests/shared/src/lu_timing.blood) measures the public operation with validation, any native packing and any internal scratch allocation. Matrix generation, restoring inputs and allocating the caller's pivot buffer are outside the timer. GETRS reuses a factor. GESV includes the factorization. All three pure builds share the same GETRS implementation. Their measured times vary with processor load and code generation.

Reproduce the complete experiment from the repository root with `python3 experiments/blocked/compare.py --ci --rounds 4 --browser`. See [setup and offline flags](../experiments/blocked/README.md). CI retains the individual cases, timing distributions, counters and samples. Performance is informational.
