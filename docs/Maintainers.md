# What a 10× LAPACK gap tells us about Blood

[Release journey](Journey.svg) · [Interactive guide](Inside-LAPACK.html) · [Detailed field notes](Blood.md) · [Measured source at 0.14.0](https://github.com/nsram/blood-lapack/tree/e403530df25c7098c5b6480ac607447bfbd5d5a1)

While exploring a statistical environment inspired by [Rustata](https://github.com/aieconomist/rustata), we needed a way to fit regressions in Blood. Blood had BLAS. We built the factorization and solve layer above it. Blood's service model let one caller switch among a scalar reference, an optimized Blood implementation and a native library. We could change one decision at a time and check the answer independently.

**For the compiler team, start with the two-row rotation.** A vector loop appeared in the assembly but never ran in our tests. **For the BLAS team, start with the three blocked factorizations.** At order 512, changing the BLAS snapshot made blocking worthwhile for all three.

## Where the time went

We used Blood 0.0.28 and f64 on a shared AMD EPYC 9V74 running Linux x86-64. We requested one library thread. Compare medians within each row. The studies ran separately.

| Question | Measured comparison | What we learned |
|---|---|---|
| [Would switching to C close the gap?](../experiments/scaling/README.md) | Cholesky, n = 512. Scalar Blood 27.81 ms, comparable C 22.38 ms, packed Blood 4.45 ms, OpenBLAS 2.78 ms. | The C loop still took eight times as long as OpenBLAS. Packing and updating independent entries in Blood preserved the scalar subtraction order and cost 64 KiB of scratch here. |
| [How much was the algorithm?](../experiments/eigen/README.md) | Eigenvectors, n = 128. SIMD Jacobi 14.406 ms, tiled Jacobi 10.585 ms, shifted QL 1.633 ms, native SYEVD 1.370 ms. | Tiling gave 1.36×. Reducing to tridiagonal form and iterating there gave 8.82× against the same baseline. QL changes rounding. |
| [How much did source changes help?](../experiments/simd/README.md#public-calls) | From 0.13.0 to 0.14.0, n = 128 with vectors. QL went from 1.649 to 1.329 ms and thin SVD from 14.293 to 11.536 ms. | Both gained 1.24× through different source changes. QL and native timings overlapped here. At 256 native was faster. Jacobi SVD still took 4.39× the native divide-and-conquer GESDD time at 128. |

The [0.15.0 table](../README.md#optimized-blood-vs-native-lapack) puts six optimized providers side by side with native LAPACK in a separate Linux run. Treat the LU ratio with care. Native calls varied from 6.24 to 52.48 ms.

## Compiler priority 1 · Reuse the checked index

The [standalone example](../experiments/simd/repro/issue.md) rotates two disjoint rows in one buffer. Repeating `a[n+i]` for the load and store produced two index calculations. After LLVM optimization, a runtime overlap check compared the second row's start with its own end. Every tested call took the scalar path.

At n = 128 with Clang 19.1.7, we counted 128 scalar subtractions. Binding `let k = n+i` once gave 31 four-lane subtractions and four scalar ones. Changing only the store address in the emitted IR to reuse the checked sum gave the same counts. All [54 observations](../experiments/simd/repro/counts.json) across Blood 0.0.28 and 0.0.29 and Clang 19, 21 and 23 passed both output checks.

**Try this first.** From the repository root on Linux x86-64 with Python 3, Blood and Clang 19 on PATH, run the diagnostic with the pinned compiler and again with a candidate build. It needs no numerical library.

```bash
python3 experiments/simd/repro/check.py --sources-only
```

Try reusing the checked sum when the earlier check dominates the store and the operands are unchanged. Aim for comparable packed work in both spellings at lengths 127, 128 and 256. Keep overflow and bounds failures intact. Test an intervening index change before generalizing the transformation. If the instruction pattern changes, inspect the generated code before interpreting counter failures.

## Compiler priority 2 · Carry bounds through helpers

- [QL rotations](../experiments/simd/README.md#which-ql-loop-ran) still ran scalar when a shared helper validated the rows. Local validation restored packed execution even though both versions named the index. Compare the inlined IR before attributing both effects to the same cause.
- [SVD](../experiments/simd/svd/README.md) already ran explicit SIMD. Using a short-lived checked column view for each access moved nine guard branches out of the fused loop. The improvement persisted with unrolling disabled. A future optimization must allow the lookahead to alias the first column on the last rotation.

## BLAS priorities · Test real consumers

The [blocked comparison](../experiments/blocked/README.md) holds the compiler and panel code fixed. At n = 512 in f64, blocking with release BLAS slowed Cholesky, LU and unpivoted QR versus their scalar references. With the newer GEMM implementation all three beat scalar. For [unpivoted QR](../experiments/blocked/qr-linux-x64.json), the blocked time fell from 223.83 to 25.37 ms. This measures the whole implementation change.

The [BLAS interface we examined](https://github.com/anomalyco/blood/blob/498706a93154872287884e3687ad6ad2bbb1ba6d/pkg/blas/blas.blood) lacked the following operations. Our f32 and f64 tests specify the subset the solvers need.

| Priority | Contract worth testing | Consumer |
|---|---|---|
| 1 · [TRSM and SYRK](../lapack/src/kernels_tests.blood) | Triangular solves and symmetric rank-k updates. Respect unit diagonals, zero coefficients, padding and the inactive triangle. | [Blocked QR](../experiments/blocked/src/qr.blood) uses both alongside GEMM. |
| 2 · [ROT](../lapack/src/rot_tests.blood) | Rotate disjoint rows of one mutable slice. Reject overlap before writing. | [QL](../lapack/src/eigen_ql.blood) uses the conventional rotation. Jacobi keeps a factored form for cancellation. |
| 3 · [SYMV and SYR2](../lapack/src/symmetric_tests.blood) | Symmetric matrix-vector products and rank-two updates. Test both triangles and positive strides. | [Householder reduction](../lapack/src/eigen_reduce.blood). The [SYR2 speedup](../experiments/simd/symmetric/README.md) depended strongly on the triangle. |

The [triangular solves and rank-k updates](../lapack/src/kernels.blood), [rotations](../lapack/src/rot.blood) and [symmetric updates](../lapack/src/symmetric.blood) use checked row-major layouts. Treat the tests as examples for API design. Negative increments fall outside this subset.

Run the 13 kernel tests with `blood test -k 'lapack.kernels.' --engine vm`. For the full [solver comparison](../experiments/simd/README.md#reproduce), use the [platform setup](Platforms.md). Keep instrumented counts separate from timings.

## Two cases to keep when optimizing

- [A pivot changes the result](../experiments/lu/README.md#one-pivot-two-outcomes). On a 66 × 66 input, grouping products differently changed the pivot and turned success into a singularity report. Record pivot and status alongside the residual.
- [A good reconstruction hides a poor eigenvalue](Eigen.md#two-tests-near-zero). For a 12 × 12 Hilbert matrix, QL's relative error across the [spectrum](../experiments/eigen/README.md#accuracy) was 5.70 × 10⁻¹⁶. On the smallest eigenvalue it was 183%, versus 1.38% for Jacobi. Keep an independent high-precision reference for weak directions.
