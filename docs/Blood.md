# What blood-lapack has taught us about Blood

Working notes for the Blood maintainers · 31 December 2026 · through blood-lapack 0.4.0

Can a single improvement to Blood BLAS speed up several independent algorithms? We tested that question by keeping the compiler, standard library and panel code fixed while changing the GEMM implementation. The latest experiment extends the earlier Cholesky and LU comparisons to Householder QR.

## One kernel, three algorithms

Each row below comes from a separate Linux x86-64 experiment on an AMD EPYC 9V74, with Blood 0.0.28, one library thread requested and square matrices of order 512. Values are median f64 milliseconds per public factorization. Compare across columns within a row. The tests ran on a shared host.

| Workload | Scalar Blood | Blocked with release BLAS | Blocked with newer BLAS | Native LAPACK |
|---|---:|---:|---:|---:|
| [Lower Cholesky, 0.2.0](../experiments/blocked/linux-x64.json) | 24.73 | 32.34 | 5.91 | 3.25 |
| [Pivoted LU, 0.3.0](../experiments/blocked/lu-linux-x64.json) | 38.51 | 50.96 | 11.31 | 7.64 |
| [Unpivoted QR, 0.4.0](../experiments/blocked/qr-linux-x64.json) | 71.97 | 223.83 | 25.37 | 13.54 |

Blocking slowed all three examples with the release BLAS. The newer BLAS made all three faster than their scalar references. For QR alone, holding the blocked algorithm fixed and replacing the BLAS snapshot reduced f64 time from 223.83 to 25.37 ms. That includes changes in the complete kernel implementation. It does not isolate the cost of individual SIMD instructions.

The [experiment](../experiments/blocked/compare.py) verifies three source files per BLAS revision. The [release](https://github.com/anomalyco/blood/tree/c3b7430d145ebedb7248e0b92a86780d14c8c211/pkg/blas) and [newer implementation](https://github.com/anomalyco/blood/tree/83a3253396092ecf9540ce71c9060b8f1b73ec12/pkg/blas) expose compatible GEMM calls. On 31 December, `package.blood`, `blas.blood` and `ref.blood` at [41ee2e34](https://github.com/anomalyco/blood/tree/41ee2e3417e134603e6484ee7db8b1486051d31e/pkg/blas) matched the newer pin byte for byte.

## A numerical check that mattered

For the three rows [1, 1−δ], [1, 1] and [1, 1+δ] with δ = 2⁻²⁸ and response [−δ, 0, δ], the exact coefficients are [−1, 1]. Accumulating the Gram matrix in f64 rounds its entries to 3, losing a direction. The [QR test](../tests/shared/src/qr_cases.blood) retains rank two and recovers the coefficients within 10⁻⁶.

For four independent [NIST reference fits](QR.md#independent-nist-data), the worst relative coefficient error of the pure f64 driver was 1.46 × 10⁻¹¹. These fits use pivoted QR. The timing gains above concern unpivoted QR. GEQP3 still recomputes trailing column norms after each pivot. At order 256, pure f64 GEQP3 took 19.96 ms versus 2.28 ms for native LAPACK. That is a useful next performance target.

## What could be reused

1. **TRSM and SYRK contracts.** Both BLAS snapshots already expose NRM2, GEMV and GEMM. We needed [local triangular solves and symmetric updates](../lapack/src/kernels.blood). The [kernel tests](../lapack/src/kernels_tests.blood) cover left and right solves, transpose, ignored diagonals, padding, zero coefficients, unused triangles and scalar tails. They can serve as acceptance criteria for upstream primitives.
2. **A consumer for testing kernels.** The [blocked QR update](../experiments/blocked/src/qr.blood) combines two GEMMs, one SYRK and one unit triangular solve. Its [independent checker](../tests/shared/src/qr_grid.blood) measures reconstruction, orthogonality and the effect of applying Q. Changing the same kernel can be checked against three factorizations without sharing their numerical oracles.
3. **Small range probes.** The [LU](../tools/probe_subnormal.c) and [QR](../tools/probe_qr_range.c) programs reproduce numerical failures directly in the tested external libraries. They run without Blood. They show why successful vendor status alone is insufficient and why we retained a pure reference layer.

Blood’s service model let the same consumer choose the portable, blocked or native implementation. The pure checks also ran in Chromium. The native layer still needed explicit layout conversion, checked workspace lengths and platform linking. The next comparison should include actual Windows x64 and Apple Silicon results, rank decisions on badly scaled inputs and the cost of packing across a wider range of shapes.

## Reproduce

Start with the [platform instructions](Platforms.md). Run `python3 tools/verify.py --ci --bench --browser` and `python3 experiments/blocked/compare.py --ci --rounds 4 --browser`. The [QR guide](QR.md) documents the external NIST data and the rank cutoff. Earlier results remain in their original release files so the history can be checked independently.
