# What blood-lapack has taught us about Blood

Working notes for the Blood maintainers · 31 December 2026 · through blood-lapack 0.14.0

[Maintainer report](Maintainers.md) · [Interactive guide](Inside-LAPACK.html) · [Release timeline](Journey.svg)

Can a single improvement to Blood BLAS speed up several independent algorithms? We tested that question by keeping the compiler, standard library and panel code fixed while changing the GEMM implementation. The SVD experiment then isolates two other operations, paired rotations and vector reductions. The symmetric eigensolver tests how much the same rotation helps when the data layout changes. Reusing the SVD for least squares connects the kernel measurements to the coefficients a user sees. Iterative refinement tests how much more we can learn about a solution from the arithmetic of its residual.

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

For four independent [NIST reference fits](QR.md#independent-nist-data), the worst relative coefficient error of the pure f64 driver was 1.46 × 10⁻¹¹. These fits use pivoted QR. The timing gains above concern unpivoted QR. In 0.4.0, GEQP3 recomputed every trailing column norm after each free pivot. At order 256, pure f64 GEQP3 took 19.96 ms versus 2.28 ms for native LAPACK. [Version 0.11.0](#what-qr-adds) revisits that cost.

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

## When a small singular value changes the answer

Our [QR example from 0.4.0](QR.md) left a question open. Two nearly identical columns gave rank two in Blood and rank one in LAPACK's DGELSY. Which answer should a user trust? In 0.7.0 we reused the thin SVD from 0.5.0 to make that decision visible.

For A = [[1, 1], [0, 1.5×10⁻⁶]] and b = [0, 1.5×10⁻⁶], the weak direction has about 7.5×10⁻⁷ of the largest singular value. At a cutoff of 10⁻⁶, the Blood SVD solution has two coefficients near 5.625×10⁻¹³. At 10⁻⁸ the same factors return [−1, 1]. The original QR solver retains both directions at 10⁻⁶. The [standalone probe](../tools/probe_rank.c) shows something subtler. DGELSY and DGELSD both choose rank one, yet the former gives coefficients twice as large. Rank alone cannot describe which directions survived. The [100-digit comparison](../evidence/rank-reference.json) checks the requested truncated SVD solution independently.

**What Blood made easy.** A [thin factor](../lapack/src/spectrum.blood) owns three vectors. Applications can select scalar Blood, SIMD Blood or native GESDD at factorization time. The subsequent solve borrows the same buffers without a provider or a native dependency. We changed the cutoff, solved additional right-hand sides and formed the pseudoinverse without rerunning the factorization. Both pure builds also passed their solve and pseudoinverse grids as WebAssembly in Chromium.

| Linux f64, 64×64, rank 48, four RHS columns | Full solve, µs | Apply saved factors, µs |
|---|---:|---:|
| Scalar Blood | 14,536 | 37.19 |
| SIMD Blood | 7,751 | 37.28 |
| GESDD + Blood | 360 | 37.69 |
| Direct GELSD | 262 | — |

[Four rounds](../evidence/rank-linux-x64.json) on the same Linux host put the bulk of the cost in factorization. The SIMD path still needed nearly 30 times the direct GELSD time for a fresh solve on this case. All three reuse measurements time the same Blood code. Each application recorded two Blood allocations, 2,448 bytes and zero buffer copies. With repeated RHS batches, a small caller-owned workspace could remove those allocations. The timing does not establish the benefit of doing that.

**A useful test for future BLAS work.** The solve contains two reductions, UᵀB and V times the scaled projection. Blood BLAS already has GEMV and GEMM in [the checked snapshot](https://github.com/anomalyco/blood/blob/b3b3ac58df3326d9992321c99a4e23195970d8d3/pkg/blas/blas.blood). Our [implementation](../lapack/src/svd_solve.blood) uses compensated f64 sums for both precisions. Benchmark any replacement against the saved-factor timings, then recheck small coefficients, unequal scales, non-unit strides, extreme RHS values and all four Penrose identities. No BLAS speedup is assumed.

**Why keep an independent reference.** On [four NIST regressions](Rank.md#independent-checks), both pure SVD paths passed the original thresholds. Two native SVD paths missed the Pontius coefficient limit. The GESDD path also missed the Wampler2 residual limit. A separate, explicit change of column units brought all configurations inside the same limits on both Linux libraries. That finding supports retaining independent certificates alongside vendor comparisons. It gives no reason to change a user's column units silently or to attribute the discrepancy to the compiler.


## The residual that ordinary arithmetic erased

The SVD work asked which directions to retain. Version 0.8.0 asks a second question. Once we choose a system and solve it, how much confidence should we place in the answer?

A one-element case gives Blood maintainers a small regression test. Let a = 1 + 2⁻²⁷, x = 1 − 2⁻²⁷ and b = 1. In f64, a × x rounds to exactly one. Subtracting that rounded product from b reports zero. The exact residual is 2⁻⁵⁴. Blood 0.0.28's `std.f64.fma` recovered the missing product bits. The [test](../tests/shared/src/refine_cases.blood) passed in the VM, native Linux and Chromium WebAssembly. The Linux release timing executable contained a scalar `vfmsub213sd` instruction. This is a useful check for preserving fused semantics across targets.

We combined that product correction with the compensated addition from the SVD solve. The same [Blood refinement loop](../lapack/src/refine_core.blood) uses LU or Cholesky through small private layers. The existing providers supply factors and solves. An application using LU only needs the LU service. No new foreign symbols were needed. Independent [exact fraction checks](../tools/refine_reference.py) evaluate the returned bits, so the numerical reference shares neither the solver nor its floating-point reductions.

**A better residual can still leave a poor solution.** The 9×9 Hilbert example met the default stopping criterion immediately in pure Blood. Its backward error was 6.17×10⁻¹⁷, yet the relative error in X was 6.53×10⁻⁷. With a zero target, one accepted correction reduced the error in X to 4.56×10⁻¹³. The next attempt stalled. The more accurate answer therefore carries the status `Stagnated`. A useful numerical API needs to distinguish the stopping reason, the error measure and the information needed to assess conditioning.

**The performance result argues for restraint.** The mixed path saved factor storage but lost to plain f64 in all 24 measured configurations. At n = 256 with four RHS columns, plain Blood LU took 4.39 ms and mixed Blood LU took 7.31 ms. With OpenBLAS factors and solves, the corresponding times were 1.17 ms and 3.87 ms. A separate LAPACKE DSGESV comparison took 0.77 ms. [Method and raw evidence](Refinement.md#timing-and-memory) explain different stopping rules and workspace costs. This comparison gives no basis for attributing the whole gap to the compiler.

A concrete next experiment would keep the factors fixed and time just the residual on one, four and eight RHS columns. Compare the current scalar FMA with contiguous SIMD across RHS columns and a conventional GEMV or GEMM residual. Include the one-element cancellation example, unequal column scales and the [exact error measurements](../evidence/refine-reference.json). A faster reduction that silently changes a stopping decision needs that difference documented.


## What explains a tenfold gap?

At order 512 the original f64 Cholesky loop took 27.81 ms in Blood. Comparable C took 22.38 ms, while the native library took 2.78 ms. These single-thread controls make the native library a poor proxy for the speed of C. The C loop itself took eight times as long as OpenBLAS.

We [followed the Linux native call](../experiments/scaling/README.md#following-the-native-call). The OpenBLAS driver solves triangular panels, packs data and calls matrix multiplication inside a symmetric update. At order 128 the triangular solve kernel accounted for the most CPU samples. At 1024, 526 of 730 samples landed in the matrix multiplication kernel. A useful benchmark needs several sizes.

[The new Blood provider](../lapack/src/panel.blood) packs prefixes so one coefficient can update several independent outputs. It retains each entry's scalar arithmetic order. At order 512, its 4.45 ms narrowed a 9.99× gap to 1.60×. At 1024 the corresponding gap fell from 14.79× to 2.10×. It costs a 16 × n f64 buffer above order 32. The scalar layer is still available without that allocation. The two matched on every checked bit across both precisions and storage orientations.

**Three concrete questions for the compiler and library teams**

1. **When does a fixed loop lose vectorization?** Changing the width from 16 to 32 took the 512 case from 4.45 ms to 21.98 ms. The 32-wide function had no packed multiply instructions. The [reproducer](../experiments/scaling/README.md#what-the-compiler-did) gives the flags, exact inputs and paired controls. Check the LLVM unrolling and vectorization decisions before attributing this to the Blood frontend.
2. **Can explicit SIMD keep the same safety with fewer checks?** In a separate rank-one update, ordinary Blood loops compiled to four groups of four doubles. The explicit f64x4 version updated four doubles at a time with checks still in the loop. Inspect whether a validated contiguous span can cover a whole sequence of loads and stores. Preserve the tail cases and avoid changing reduction order silently.
3. **Can a fixed buffer use the same named constant as the loop?** Blood 0.0.28 and 0.0.29 accept the constant in an index expression. Both reject it in the array type and repeat count. The experiment must change four literals alongside the panel constant. [Issue #863](https://github.com/anomalyco/blood/issues/863) already describes the request.

These controls isolate single-thread work. They make no claim that Cholesky explains the entire gap for Jacobi SVD or symmetric eigenproblems, whose native algorithms also differ.

## When rounding changes a pivot

Moving from Cholesky to LU adds a dependency. A small rounding difference in one panel can change the next row interchange. The [66 × 66 example](../experiments/lu/README.md#one-pivot-two-outcomes) makes the consequence visible in both precisions. Scalar Blood and the new packed provider chose row 65 and finished. Both tested Blood BLAS builds of the older blocked algorithm and Linux OpenBLAS chose row 66 and reported singularity on the last step. The matrix is extremely ill-conditioned. Neither a backend failure nor general numerical superiority follows from this example.

**What worked in Blood.** The [LU provider](../lapack/src/lu_panel.blood) keeps independent columns in separate lanes. It subtracts each product in pivot order, reuses one fixed-size packed block and skips zero pivots. At order 512 this reduced f64 factorization time from 41.35 to 7.56 ms. It matched the scalar factors, pivots and solutions on all 648 grid cases in Linux release builds and Chromium. The standard grid also checks reconstruction and solution errors independently.

**What the compiler team can inspect.** The [paired builds](../experiments/lu/README.md#what-the-compiler-emitted) both vectorized the same 32-column update. The ordinary f64 loop wrote eight vectors back to stack storage on each depth step. Explicit `std.simd` accumulators kept them in registers through the loop. Can the optimizer sink those stores until after the last use of the accumulators while preserving checked indexing and strict floating-point order? The ordinary loop already delivered most of the speedup. A rule that always favors explicit SIMD would miss the different result for Cholesky.

**What a library can expose.** At order 512 the native f64 path took 6.99 ms end to end. Giving the same OpenBLAS build column-major data with validation still enabled brought that to 4.37 ms. A checked view with layout and leading dimension could help clients reuse existing column-major data. A separate ordered update could serve factorizations that care about the scalar recurrence. General GEMM users should remain free to use a different reduction order.

## What QR adds

How far can ordinary Blood loops take us? In LU, explicit SIMD kept accumulators in registers. In [QR](../experiments/qr/README.md), adjacent columns of a Householder update are independent. Expressing them as checked row slices let the compiler generate SIMD while keeping each dot product in its original order. The same f64 work vector supports projection and pivot selection. At 512 columns it cost 4,104 bytes on the Blood heap.

**An experiment for the compiler team.** We moved the finite check on updated entries to a final pass, keeping input validation and range checks. Putting the early exit back inside the loop increased the f64 time for a 512 × 512 factorization from 18.93 to 55.06 ms. With Clang 19 on x86-64-v3, the [two builds](../experiments/qr/README.md#reproduce) both had packed additions in the projection. Only the loop without the early exit had packed subtractions in the update. The timings include the check itself. An early return changes which writes are visible on failure, so a compiler has good reason to preserve it. A diagnostic explaining missed vectorization could help authors decide when a separate bulk finite check is safe.

**An experiment for the library team.** The [native profile](../experiments/qr/native.md) put 39% of unpivoted QR samples in a matrix multiplication kernel. With pivoting, matrix–vector kernels and their helpers accounted for 67%. A useful Blood BLAS test would pair a row-major transposed GEMV with a rank-one update, offering f64 accumulation for f32 inputs. For pivot selection, a separate [screen for candidate columns](../lapack/src/qr_ordered.blood) let us reserve scaled norms for close contenders. At order 512 the f64 time fell from 156.08 to 30.52 ms with the row update held fixed. On a 256 × 256 identity matrix every column tied and screening cost an extra 1.10 ms. Keep both inputs in the benchmark.

**Why retain independent checks.** The new provider matched the scalar factors, pivots and fitted solutions throughout the comparison grid. Yet in a [67 × 67 example](../experiments/qr/README.md#where-scalar-agreement-falls-short) the first update reduces to 1 − ((1 + M) − M). At M = 2²⁵, widening the f32 arithmetic preserved the exact zero that both earlier blocked implementations lost. At M = 2⁵⁴, even f64 lost the unit. Both scalar and optimized Blood returned one, while Linux OpenBLAS returned zero. Together with the LU example, this gives maintainers two small cases where the choice of accumulation order matters in opposite directions.

## Two native SVDs

In 0.5.0 our SIMD Jacobi SVD took 9.44 times as long as native GESDD at 128 × 128 in f64. How much of that difference can appear without changing languages? We ran [two drivers in one Linux library](../experiments/svd/native.md) on the same data, on one CPU, requesting both sets of vectors. Native Jacobi took 13.11 ms and divide and conquer took 2.29 ms. That is a **5.73× difference within LAPACK**. The drivers differ in convergence tests, arithmetic and data movement. A language cost cannot be inferred by subtracting timing ratios.

**What the profile changed.** More than half of the native Jacobi samples landed in vector additions and modified rotations. The original Blood implementation rotated two columns, read them again to measure both lengths, then read one again for its next dot product. In [SvdFast](../lapack/src/svd_fast.blood), three reductions consume the new values as the rotation produces them. The four-lane addition order stays the same. On the dense 128 × 128 problem, 62,036 of 97,536 dot products were available from the preceding rotation. On the identity matrix none were. [Controlled builds](../experiments/svd/README.md#what-saved-time) separate the effect of each change.

**A useful compiler experiment.** With Blood 0.0.28 and Clang 19, the three accumulators stayed in vector registers. The same four-element loop contained three branches to integer overflow traps and six to bounds traps. Can a checked span covering the full vectorized prefix establish those bounds once? Compare the same arithmetic on three validated spans, keep the scalar tail and test invalid lengths before the first store. We measured the checks in generated code. Their individual timing cost is unknown.

**A useful numerical library experiment.** A safe paired rotation that returns squared lengths would cover most of the gain without knowing which column comes next. Let the caller choose how to handle unsafe lengths. Our [nine-row test](../checks/portable/src/svd_fast_tests.blood) has two nonzero singular values. One squared length rounds to zero. A scaled retry retains that direction and recovers the coefficients [1, −1]. Test this case before substituting a faster rotation or reduction. The same test also covers the opposite extreme where squaring overflows.

## What changed the eigenvalue timings

The 0.6.0 measurements left a tenfold gap between two implementations of the same service. In 0.13.0 we could separate three decisions on one CPU. The [experiment](../experiments/eigen/README.md) keeps the input, jobs, test limits and compiler fixed.

| f64 at order 128 | Values, ms | With vectors, ms | What changed |
|---|---:|---:|---|
| SIMD Jacobi | 10.155 | 14.406 | Starting implementation |
| Tiled Jacobi | 7.043 | 10.585 | Gather one pivot row and replay independent updates in batches |
| Shifted QL | 0.616 | 1.633 | Reduce once to tridiagonal form and iterate there |
| Native SYEVD | 0.603 | 1.370 | Native reduction and different tridiagonal solvers |

Memory access mattered. The larger gain came from changing how much of the matrix each iteration touches. In our [native driver control](../experiments/eigen/native.md), switching LAPACK drivers alone gave a 2.77× improvement for vectors at 128. Attributing a whole driver comparison to language overhead would have sent us looking in the wrong place.

**Measure which loop runs.** The ordinary Blood loop updating two adjacent rows of Qᵀ produced packed instructions in the Linux release assembly. [Execution counts](../experiments/eigen/README.md#did-the-vector-loop-run) show that all 260,876 rotations reached the second comparison in the vector memory check and none took the packed loop. Explicit `std.simd.f64x4` executed 8,348,032 packed iterations for the same work. In separate uninstrumented runs this reduced full vector time from 2.94 to 1.56 ms. An upstream experiment could give the compiler two checked disjoint mutable row spans, then test whether ordinary arithmetic stays vectorized. Verify odd lengths, bounds errors and both outputs before comparing speeds. This is a performance observation for Blood 0.0.28 and Clang 19.

**Three useful BLAS operations.** Neither BLAS snapshot above exposes SYMV, SYR2 or ROT. [Householder reduction](../lapack/src/eigen_reduce.blood) supplies a workload for symmetric matrix-vector multiplication and rank-two updates. Only the selected triangle may be read. [QL rotations](../lapack/src/eigen_ql.blood) supply a workload for ROT. The sine and cosine are both needed here since a rotation can approach 90 degrees. The Jacobi path benefits from its different, factored expression when two terms cancel.

**One accuracy test connects two releases.** In 0.8.0, rounding a product to one hid a solve residual. Put those same factors on a symmetric matrix's diagonal with unit off-diagonal. The same rounding hides a negative eigenvalue. A fused product correction recovers its sign in the two-by-two QL finish. The [Hilbert counterexample](Eigen.md#two-tests-near-zero) explains why the original Jacobi path still matters. Tiny eigenvalues can lose relative accuracy during earlier transformations even if the reconstructed matrix is excellent.

## Why a generated vector loop never ran

The 0.13.0 run left a puzzle. Clang had generated packed instructions for an ordinary rotation, yet every measured call took the scalar path. Could we explain it without an eigensolver? In 0.14.0 we reduced it to two adjacent rows, one buffer and a repeated index.

```blood
for i in 0..n {
    let l = a[i]
    let r = a[n+i]
    a[i] = c*l-s*r
    a[n+i] = s*l+c*r
}
```

On Linux x86-64 the load used the checked sum. The store recomputed the index. LLVM's optimized overlap check compared the start of the second row with its own end, so the packed path was unreachable for the tested inputs. One local binding, `let k = n+i`, used in both places restored SIMD. In a separate control we changed only the store address in the emitted IR to use the already checked result. This gave the same packed counts. All safety checks were retained.

The [minimal example](../experiments/simd/repro/issue.md) and [54 observations](../experiments/simd/repro/counts.json) cover Blood 0.0.28 and 0.0.29 with Clang 19, 21 and 23. At n = 128, Clang 19 went from 128 scalar subtractions to 31 four-lane subtractions and four scalar ones. This is a performance issue. Every numerical assertion passed.

**What we would test upstream.** Reuse a checked index when its operands are unchanged and the earlier successful check dominates the access. Keep negative tests for an intervening index change, an overflow and a short slice. Count work on the executed path with equal, adjacent and genuinely overlapping address ranges where the language permits them. Static instruction counts missed the problem here.

**How far this carries.** The [real QL loop](../experiments/simd/README.md#which-ql-loop-ran) benefits from reusing an index. Keeping the two-row layout checks local also matters. With our shared span helper it still selected the scalar fallback. With local validation Clang processed eight pairs per iteration using two four-lane operations. This second effect merits its own investigation. [SVD](../experiments/simd/svd/README.md) showed a different problem. Its explicit vector loop ran, but the fused body contained nine branches to overflow or bounds traps. Passing checked column views moved the guards outside the packed loop. The benefit persisted in a control with unrolling disabled.

**What to keep for a future compiler.** Both public calls ran 1.24× faster than the tagged 0.13.0 builds at order 128 in f64. Keep the same compiler pin, input, thread count and numerical checks when comparing source changes. For a compiler fix, hold the source constant and rerun the small counter test first, then the [solver comparison](../experiments/simd/README.md#reproduce). This leaves parallel scaling as a separate question.

## What could be reused

1. **TRSM and SYRK contracts.** Both BLAS snapshots already expose NRM2, GEMV and GEMM. We needed [local triangular solves and symmetric updates](../lapack/src/kernels.blood). The [kernel tests](../lapack/src/kernels_tests.blood) cover left and right solves, transpose, ignored diagonals, padding, zero coefficients, unused triangles and scalar tails. They can serve as acceptance criteria for upstream primitives.
2. **A consumer for testing kernels.** The [blocked QR update](../experiments/blocked/src/qr.blood) combines two GEMMs, one SYRK and one unit triangular solve. Its [independent checker](../tests/shared/src/qr_grid.blood) measures reconstruction, orthogonality and the effect of applying Q. Changing the same kernel can be checked against three factorizations without sharing their numerical oracles.
3. **Small range probes.** The [LU](../tools/probe_subnormal.c) and [QR](../tools/probe_qr_range.c) programs reproduce numerical failures directly in the tested external libraries. They run without Blood. They show why successful vendor status alone is insufficient and why we retained a pure reference layer.
4. **ROT, SYMV and SYR2 contracts.** The [row kernels](../lapack/src/rot.blood) cover separate vectors and disjoint rows in one mutable slice. The [symmetric kernels](../lapack/src/symmetric.blood) operate on a selected triangle. The [BLAS service at 498706a9](https://github.com/anomalyco/blood/blob/498706a93154872287884e3687ad6ad2bbb1ba6d/pkg/blas/blas.blood) matched the previously examined newer interface byte for byte. It still lacked these three operations.

Blood’s service model let the same consumer choose the portable, blocked or native implementation. The pure checks also ran in Chromium. The native layer still needed explicit layout conversion, checked workspace lengths and platform linking. The [0.6.0 rerun](https://github.com/nsram/blood-lapack/actions/runs/53031399668) and [0.7.0 workflow](https://github.com/nsram/blood-lapack/actions/runs/53031606991) passed on all three platforms. The [0.8.0 workflow](https://github.com/nsram/blood-lapack/actions/runs/53035573535) also passed. The [0.9.0 workflow](https://github.com/nsram/blood-lapack/actions/runs/53040463455) passed on Linux, Windows and Apple Silicon. The [0.10.0 rerun](https://github.com/nsram/blood-lapack/actions/runs/53048761080) and [0.11.0 workflow](https://github.com/nsram/blood-lapack/actions/runs/53049033548) passed on all three platforms. The [0.12.0 workflow](https://github.com/nsram/blood-lapack/actions/runs/53051139185) also passed on all three. The [0.13.0 workflow](https://github.com/nsram/blood-lapack/actions/runs/53053542594) passed across all three platforms. The [0.14.0 workflow](https://github.com/nsram/blood-lapack/actions/runs/53057264937) passed on all three platforms. The timing studies here are from Linux. The [0.15.0 comparison](../README.md#optimized-blood-vs-native-lapack) used the same solvers in a separate local run.

## Reproduce

Start with the [platform instructions](Platforms.md). The [SIMD study](../experiments/simd/README.md#reproduce) gives the current benchmark and compiler diagnostics. The [eigenvalue study](../experiments/eigen/README.md#reproduce) preserves the earlier rotation control. The [fused SVD study](../experiments/svd/README.md#reproduce) includes the controls, the compiler inspection and the previous release comparison. The [QR study](../experiments/qr/README.md#reproduce) includes separate controls for vectorization and pivot selection. The [LU study](../experiments/lu/README.md#reproduce) includes the timing controls and pivot probe. Run `python3 tools/verify.py --ci --bench --browser` and `python3 experiments/blocked/compare.py --ci --rounds 4 --browser`. Run `python3 tools/svd.py --isolate --rounds 5` for the SVD comparison and `python3 tools/eigen.py --fast --rounds 10` for symmetric eigenproblems. Run `python3 tools/rank.py --rounds 4` for SVD solves and factor reuse. For refinement run `python3 tools/refine.py --rounds 5` and `python3 tools/refine_reference.py`. The [rank guide](Rank.md) includes the high-precision and NIST experiments. The [SVD guide](SVD.md) describes the high-precision check. The [QR guide](QR.md) documents the external NIST data and the rank cutoff. Earlier results remain in their original release files so the history can be checked independently.
