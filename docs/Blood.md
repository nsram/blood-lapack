# What blood-lapack has taught us about Blood

Working notes for the Blood maintainers · 31 December 2026 · through blood-lapack 0.6.0

Can a single improvement to Blood BLAS speed up several independent algorithms? We tested that question by keeping the compiler, standard library and panel code fixed while changing the GEMM implementation. The SVD experiment then isolates two other operations, paired rotations and vector reductions. The symmetric eigensolver tests how much the same rotation helps when the data layout changes.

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

## SVD gives us a different test of Blood

Cholesky, LU and QR exposed the value of matrix multiplication. [Thin SVD](SVD.md) asks what happens when much of the work is in reductions and rotations. Our one-sided Jacobi method repeatedly reads two columns, measures their correlation, rotates the pair and rechecks their lengths. It uses local Blood kernels and no GEMM. The native comparison uses divide-and-conquer GESDD.

We varied two SIMD choices independently on the same 128×128 f64 input. A temporary control build flips the rotation switch while leaving the dot-product switch alone. Each build passed 1,445 cases. Times are medians of five round medians on the same Linux host, one logical CPU and one requested library thread.

| Dot products and norms | Pair rotations | ms |
|---|---|---:|
| Scalar | Scalar | 47.79 |
| Scalar | Four lanes | 34.83 |
| Four lanes | Scalar | 32.17 |
| Four lanes | Four lanes | 22.69 |
| Native GESDD | Vendor implementation | 2.40 |

[Full timings and controls](../evidence/svd-linux-x64.json) show a 2.11× speedup over scalar Blood here. Native GESDD was still 9.44× faster. The ratio includes the algorithm difference. Both pure paths used three allocations and recorded zero buffer copies. The correlation reduction order can influence how many rotations Jacobi needs. No single instruction or compiler change explains the entire difference.

**A concrete BLAS question.** Blood [0.0.28](https://github.com/anomalyco/blood/blob/c3b7430d145ebedb7248e0b92a86780d14c8c211/pkg/blas/blas.blood) and the [31 December snapshot](https://github.com/anomalyco/blood/blob/28be0190c321b4931529a9ff4384b8f5f8667dcd/pkg/blas/blas.blood) expose DOT and NRM2 but lack SROT and DROT. Their interfaces are a natural place to explore safe, allocation-free rotation of two disjoint regions in one buffer. Test short vectors, tails, offsets, invalid overlap and cancellation. Our [local rotation](../lapack/src/jacobi.blood) uses a factored tangent form. A conventional BLAS rotation takes a rounded cosine and sine, so substitution needs numerical tests. We did not benchmark Blood BLAS DOT or NRM2 against the local reductions.

**A useful accuracy test.** The weak column pair from QR also gives SVD a known small singular value. For the 12×12 Hilbert matrix, all f64 implementations had whole-spectrum errors below 1.1×10⁻¹⁵, yet the smallest value was off by 0.91% to 3.83%. A test suite that checks only reconstruction would miss that distinction. [Independent references](../evidence/svd-reference.json), projector comparisons for repeated values and the scaled outer products make these differences visible.

## A second consumer for plane rotations

Can the same rotation kernel help with a different matrix layout? In 0.6.0 we moved the SVD rotation and power-of-two scaling into [shared Blood code](../lapack/src/jacobi.blood) and used it for [symmetric eigenproblems](Eigen.md). Repeating the five SVD grid summaries and the independent reference checks reproduced the previous accuracy results. The [0.5.0 workflow](https://github.com/nsram/blood-lapack/actions/runs/53025511082) passed on Linux, Windows and Apple Silicon before this release.

| Eigenproblem at n = 128, f64 | Scalar ms | SIMD ms | Native ms | Scalar / SIMD |
|---|---:|---:|---:|---:|
| Eigenvalues only | 12.51 | 10.83 | 0.61 | 1.16× |
| Eigenvalues and eigenvectors | 26.03 | 13.91 | 1.37 | 1.87× |

[Six rounds](../evidence/eigen-linux-x64.json) suggest where contiguous access matters. Each Jacobi step can rotate two complete eigenvectors as adjacent runs of elements. Within a packed triangle, only a prefix is contiguous and the remaining entries are strided. Omitting eigenvectors removes a large part of the vectorizable work. At n = 128 the f32 values-only speedup was effectively zero. Native SYEVD still has a large algorithmic advantage at these sizes.

The two pure builds returned identical bits for 24,984 tested output elements on Linux and independently in Chromium. This is worth measuring across compiler releases. The [diagnostic](../checks/portable/src/eigen_compare.blood) reports changes without failing a mathematically valid basis choice. The [current BLAS snapshot](https://github.com/anomalyco/blood/blob/dc3735e35d25b3339aa3eaf8be991cc98073883e/pkg/blas/blas.blood) still has no SROT or DROT. Its manifest, interface and reference implementation matched the newer BLAS pin byte for byte.

A [two-by-two regression](Eigen.md#the-small-eigenvalue-that-a-residual-missed) also exposed a mistake in our own convergence test. An off-diagonal entry below machine epsilon carried the entire negative eigenvalue. Switching to a threshold based on the geometric mean recovered its sign and magnitude. The example gives maintainers a small consumer test for future rotations, including their behavior near zero. It provides no evidence of a compiler defect.

## What could be reused

1. **TRSM and SYRK contracts.** Both BLAS snapshots already expose NRM2, GEMV and GEMM. We needed [local triangular solves and symmetric updates](../lapack/src/kernels.blood). The [kernel tests](../lapack/src/kernels_tests.blood) cover left and right solves, transpose, ignored diagonals, padding, zero coefficients, unused triangles and scalar tails. They can serve as acceptance criteria for upstream primitives.
2. **A consumer for testing kernels.** The [blocked QR update](../experiments/blocked/src/qr.blood) combines two GEMMs, one SYRK and one unit triangular solve. Its [independent checker](../tests/shared/src/qr_grid.blood) measures reconstruction, orthogonality and the effect of applying Q. Changing the same kernel can be checked against three factorizations without sharing their numerical oracles.
3. **Small range probes.** The [LU](../tools/probe_subnormal.c) and [QR](../tools/probe_qr_range.c) programs reproduce numerical failures directly in the tested external libraries. They run without Blood. They show why successful vendor status alone is insufficient and why we retained a pure reference layer.

Blood’s service model let the same consumer choose the portable, blocked or native implementation. The pure checks also ran in Chromium. The native layer still needed explicit layout conversion, checked workspace lengths and platform linking. The next comparison should include actual Windows x64 and Apple Silicon results, rank decisions on badly scaled inputs and the cost of packing across a wider range of shapes.

## Reproduce

Start with the [platform instructions](Platforms.md). Run `python3 tools/verify.py --ci --bench --browser` and `python3 experiments/blocked/compare.py --ci --rounds 4 --browser`. Run `python3 tools/svd.py --isolate --rounds 5` for the SVD comparison and `python3 tools/eigen.py --rounds 6` for symmetric eigenproblems. The [SVD guide](SVD.md) describes the high-precision check. The [QR guide](QR.md) documents the external NIST data and the rank cutoff. Earlier results remain in their original release files so the history can be checked independently.
