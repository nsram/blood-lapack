# blood-lapack

**Cholesky, LU, QR, least squares, thin SVD and symmetric eigenproblems for Blood 0.0.28** · Package version 0.15.0

Factor a real matrix, solve a system or compute a pseudoinverse. [Iterative refinement](docs/Refinement.md) adds per-column error checks and an optional mixed-precision solve for LU and Cholesky. The [SVD least-squares guide](docs/Rank.md) shows when dropping one weak direction changes the answer and how to reuse factors across solves. Both precisions use row-major slices with optional row padding. Choose a pure Blood provider or the host's numerical library at the application boundary, following [Blood's BLAS design](https://github.com/anomalyco/blood/tree/c3b7430d145ebedb7248e0b92a86780d14c8c211/pkg/blas).

| Problem | Service | Factor | Solve from a factor | Factor and solve |
|---|---|---|---|---|
| Symmetric positive definite | `lapack.Lapack` | `spotrf`, `dpotrf` | `spotrs`, `dpotrs` | Call POTRF then POTRS |
| [General real matrix](docs/LU.md) | `lapack.Lu` | `sgetrf`, `dgetrf` | `sgetrs`, `dgetrs` | `sgesv`, `dgesv` |
| [Refined square solve](docs/Refinement.md) | `lapack.Lu` or `lapack.Lapack` | Reused across corrections | Per-RHS diagnostics | `srefine_lu`, `drefine_lu`, `srefine_spd`, `drefine_spd` |
| [Rectangular or rank-deficient](docs/QR.md) | `lapack.Qr` | GEQRF or pivoted GEQP3 | ORGQR forms Q, ORMQR applies it | `sleast_squares`, `dleast_squares` |
| [Thin singular value decomposition](docs/SVD.md) | `lapack.Svd` | `sgesdd`, `dgesdd` | Returns U, singular values and Vᵀ | — |
| [SVD minimum-norm least squares](docs/Rank.md) | `lapack.Svd` | `sfactor_svd`, `dfactor_svd` | `ssvd_solve`, `dsvd_solve` | `ssvd_least_squares`, `dsvd_least_squares` |
| [Pseudoinverse](docs/Rank.md) | `lapack.Svd` | Reuse the thin SVD | `ssvd_pinv`, `dsvd_pinv` | `spinv`, `dpinv` |
| [Real symmetric eigenproblem](docs/Eigen.md) | `lapack.Eigen` | `ssyevd`, `dsyevd` | Ascending eigenvalues and orthonormal eigenvectors | `ssyevd_values`, `dsyevd_values` skip vectors |

GETRF accepts square, tall and wide matrices. LU solves require a square system. GETRS supports both A and Aᵀ. The `s` prefix selects f32 and `d` selects f64.

## Inside LAPACK · 0.15.0

We started with a question about fitting regressions in Blood. By 0.14.0 we had reduced a performance puzzle in an eigensolver to two rows of numbers and a repeated index. In 0.15.0 we published the experiments and a guide to the algorithms.

- **[For Blood maintainers](docs/Maintainers.md)** covers the compiler reproducer, five useful BLAS operations and small accuracy tests. The [experiment notes](docs/Blood.md) explain how we separated algorithm changes, memory layout and code generation.
- **[The release journey](https://nsram.github.io/blood-lapack/Journey.html)** traces 0.1.0 through 0.15.0 in three diagrams. Open [Foundations](docs/Journey-01.png), [Numerical accuracy](docs/Journey-02.png) or [Optimization](docs/Journey-03.png), or read the [three-page PDF](docs/Journey.pdf). The last diagram compares six optimized Blood routines with native LAPACK.
- **[Inside LAPACK](docs/Inside-LAPACK.html)** has eleven interactive chapters. Download the HTML and open it in a browser, or open [docs/index.html](docs/index.html) from a checkout. The examples run locally in JavaScript. The timings and instruction counts come from the Blood experiments.

This release keeps the 0.14.0 solver code, Blood 0.0.28 pin and CI workflows. To publish the static site, select **Settings → Pages → Deploy from a branch → main → /docs** and save. The empty `docs/.nojekyll` file tells GitHub Pages to serve the files directly.

### Optimized Blood vs native LAPACK

One local Linux run of the CI benchmark with the 0.15.0 package. The [132 samples](evidence/journey-linux-x64.json) cover 11 timed calls after three warmups per provider and job. The columns show f64 median milliseconds. Ratios divide the unrounded Blood median by the native median. Below 1× means Blood took less time in this run.

| Job | n | Blood provider | Blood ms | Native ms | Blood / native |
|---|---:|---|---:|---:|---:|
| POTRF lower | 512 | Panel | 3.718 | 2.110 | 1.76× |
| GETRF | 512 | LuPanel | 5.323 | 7.495 | 0.71× |
| GEQRF | 512 | QrPanel | 19.105 | 12.026 | 1.59× |
| GEQP3 | 256 | QrPanel | 4.636 | 2.416 | 1.92× |
| GESDD thin, U and Vᵀ | 128 | SvdFast | 8.783 | 2.408 | 3.65× |
| SYEVD with vectors | 128 | EigenQl | 1.261 | 1.210 | 1.04× |

The shared AMD EPYC 9V74 host ran Debian x86-64, Clang 19.1.7, LAPACKE 3.12.1 and OpenBLAS 0.3.29. We pinned the process to one logical CPU and requested one library thread. Native LU ranged from 6.24 to 52.48 ms and the eigenpair timing ranges overlapped. The earlier studies below used separate runs. Compare providers within a row.

To regenerate the table from a local run or an extracted Actions artifact, give [tools/journey.py](tools/journey.py) one or more `results.json` paths. It checks the run status and recomputes medians from the raw samples. Each platform gets its own table. Add `--json` for the per-call data.

```sh
python3 tools/verify.py --ci --bench
python3 tools/journey.py ci-results/results.json
```


## Checked SIMD loops in 0.14.0

One repeated index expression kept a generated SIMD loop from running. The [standalone Blood example](experiments/simd/repro/issue.md) reproduces this on two Blood releases and three Clang versions. In the solver, `EigenQl` now rotates checked row pairs using ordinary Blood code. `SvdFast` gives each SIMD operation a checked column view. The local [ROT, SYMV and SYR2 kernels](experiments/simd/README.md#reusable-kernels) support both precisions.

| 128 × 128 f64, single thread | 0.13.0 | 0.14.0 | Native |
|---|---:|---:|---:|
| Thin SVD with vectors | 14.293 ms | 11.536 ms | 2.625 ms |
| Symmetric QL with vectors | 1.649 ms | 1.329 ms | 1.406 ms |

Both improved by 1.24× on this Linux host. Native and QL timings overlap at 128. Native pulled ahead at 256. See the [release comparison and execution counts](experiments/simd/README.md) and [notes for Blood maintainers](docs/Blood.md#why-a-generated-vector-loop-never-ran). The measurements below come from separate, earlier runs.

## Single-thread symmetric eigenproblems in 0.13.0

Two new pure Blood providers use the existing `lapack.Eigen` interface. Use `lapack.EigenFast` to keep the Jacobi rotation order and improve memory access. Try `lapack.EigenQl` for dense problems when you can afford a larger work array. It reduces the matrix to tridiagonal form and solves that smaller representation with shifted QL. Both support f32 and f64, either triangle and both jobs.

| 128 × 128 f64, Linux | SIMD Jacobi | Tiled Jacobi | Shifted QL | Native SYEVD |
|---|---:|---:|---:|---:|
| Eigenvalues, ms | 10.155 | 7.043 | 0.616 | 0.603 |
| With vectors, ms | 14.406 | 10.585 | 1.633 | 1.370 |

These are ten-round medians on one shared x86-64 machine. Tiled Jacobi matched SIMD Jacobi on 442,552 output slots including guards. QL changes the arithmetic. In one ill-conditioned example it gave a good reconstruction but a large relative error in the smallest eigenvalue. See the [timings and controls](experiments/eigen/README.md), [accuracy examples](docs/Eigen.md#two-tests-near-zero) and [maintainer notes](docs/Blood.md#what-changed-the-eigenvalue-timings).

## Single-thread SVD in 0.12.0

Choose `lapack.SvdFast` for an opt-in thin SVD in pure Blood. One SIMD pass rotates two columns, measures both new lengths and prepares the dot product for the next pair. The provider also works with the existing minimum-norm solve and pseudoinverse. It has the same scratch size as `SvdSimd`.

`SvdFast` took 12.91 ms on the 128 × 128 f64 problem in our single-thread Linux run, down from 19.51 ms with `SvdSimd`. The native GESDD driver took 2.17 ms. A separate [comparison of two LAPACK algorithms](experiments/svd/native.md) helps explain that gap. See the [measurements and accuracy checks](experiments/svd/README.md) and [notes for Blood maintainers](docs/Blood.md#two-native-svds).

## Single-thread QR in 0.11.0

Choose `lapack.QrPanel` to factor a general matrix with or without column pivoting. The same provider works with the existing least-squares driver. It preserves the scalar order of the Householder updates, widens f32 products to f64 and rechecks close pivot candidates with scaled norms. It needs one f64 work vector of length n. The scalar reference and the native library remain available.

```blood
provide { lapack.QrPanel } {
    lapack.Qr.dgeqp3(m,n,mut a,lda,mut jpvt,mut tau)?
}
```

Initialize `jpvt` to zero for free pivoting. On return it contains zero-based original column indices. See [timings and the cancellation test](experiments/qr/README.md), [native QR profiling](experiments/qr/native.md) and [notes for the Blood maintainers](docs/Blood.md#what-qr-adds).

## Single-thread LU in 0.10.0

Choose `lapack.LuPanel` for a pure Blood LU factorization with partial pivoting in f32 or f64. It packs a 32 × 32 block and updates independent columns with SIMD. Each entry keeps the subtraction order of `lapack.LuRef`. GETRS uses the existing triangular solves. The scalar and native providers remain available.

```blood
provide { lapack.LuPanel } {
    lapack.Lu.dgetrf(m,n,mut a,lda,mut piv)?
}
```

On one Linux x86-64 host, 512 × 512 GETRF took 4.35 ms in f32 and 7.56 ms in f64, 8.01× and 5.47× faster than scalar Blood. The native provider took 3.36 and 6.99 ms. The [LU measurements](experiments/lu/README.md) separate the cost of converting native inputs from the cost of computation. The [maintainer notes](docs/Blood.md#when-rounding-changes-a-pivot) show how rounding changed the reported singularity of a 66 × 66 matrix.

## Single-thread Cholesky in 0.9.0

Choose `lapack.Panel` in place of `lapack.Ref` for packed Cholesky in either precision. The scalar reference remains unchanged. Panel uses one linear workspace above order 32. It preserves the order of subtraction within each factor entry and reuses the reference solves. No external BLAS or additional threads are required.

```blood
provide { lapack.Panel } {
    lapack.Lapack.dpotrf(.Lower,n,mut a,ld)?
}
```

On one Linux x86-64 host at n = 512, f64 lower Cholesky took 27.81 ms with Ref, 4.45 ms with Panel and 2.78 ms with OpenBLAS. The [single-thread study](experiments/scaling/README.md) compares Blood and C, follows the native call into its kernels and tests the effect of changing the panel width. [Notes for Blood maintainers](docs/Blood.md#what-explains-a-tenfold-gap) summarize what we learned.

## GitHub Actions

The [CI workflow](.github/workflows/ci.yml) runs on pushes and pull requests. To run it manually, select **Actions → Blood LAPACK CI → Run workflow**. The separate [Cholesky experiment](.github/workflows/experiment.yml) runs only on manual dispatch. Run it once the workflow is on the default branch. It compares the scalar provider, blocked Cholesky, LU and QR with two versions of Blood BLAS, and native LAPACK on the same three platforms. See [results and reproduction](experiments/blocked/README.md).

| Runner | Architecture | Native library |
|---|---|---|
| `ubuntu-24.04` | x86-64 | LAPACKE and OpenBLAS pthread |
| `windows-2025` | x64 | OpenBLAS 0.3.34 with LAPACKE, MSVC and LLVM |
| `macos-15` | Apple Silicon ARM64 | Apple Accelerate |

Each job installs the checksum-pinned Blood 0.0.28 release, checks architecture and linkage, and runs the reference, panel and native checks for Cholesky, LU and QR. The jobs run independently. A failure on one runner leaves the others running. No repository secrets are required.

Each job checks the following.

- Type and ownership checks, lint, 88 portable VM tests, 160 native release tests and two examples. Linux also repeats the native suite with both heap guard modes.
- 744 Cholesky factorizations per provider across 31 orders, three seeds, two strides, both triangles and both precisions. CI checks the complete case grid and compares each relative Frobenius residual against `50 × n × machine epsilon`.
- 336 Cholesky solve checks per provider across 14 sizes, both precisions and triangles, two strides and 1, 3 or 8 right-hand sides. Check the known solution, reconstruct B and verify read-only factors and untouched padding.
- The Cholesky panel provider runs the same factor and solve grids. Compare 9,762,576 storage elements with the scalar implementation bit for bit. Time lower POTRF at orders 64, 256 and 512 for all three providers.
- 648 LU records per provider. They cover 108 GETRF reconstructions, 180 GETRS solves for A, 180 for Aᵀ and 180 GESV calls. The grid checks pivot ranges, solution errors and residuals, including on padded buffers.
- Compare `LuPanel` with `LuRef` on 1,932,840 slots including pivot sentinels and row padding. Record a separate rounding-sensitive pivot decision for each provider. Time GETRF and GESV on all three paths.
- 328 QR checks and 224 least-squares cases per provider. The grids check column permutations, reconstruction, orthogonality, applying Q on either side, numerical rank, residual stationarity and minimum-norm solutions.
- Compare `QrPanel` and `QrRef` bit for bit across 595,728 factor, reflector, permutation and solution slots. Check the fitted ranks and time both unpivoted and pivoted QR.
- 320 known-spectrum SVD cases and 1,125 scaled f64 cases for each of `SvdRef`, `SvdSimd`, `SvdFast` and native GESDD. Compare `SvdFast` to `SvdSimd` bit for bit on 184 more inputs, including padded outputs. Compare reconstruction, orthogonality, spectra and repeated-value subspaces. Measure both precisions at 16×16, 64×64, 128×128, 128×32 and 32×128.
- 1,152 symmetric matrices for each of `EigenRef`, `EigenSimd`, `EigenFast`, `EigenQl` and native SYEVD. For each, check both eigenpairs and eigenvalues alone. Exercise signed, repeated, clustered, rank-deficient, zero and positive spectra, both input triangles, NaN guards and extreme scales. Compare scalar and SIMD output bits separately. Require `EigenFast` to match `EigenSimd` bit for bit on 168 additional inputs. Benchmark both jobs at orders 16, 64 and 128 in each precision.
- 224 minimum-norm solves per path using scalar Blood, SIMD Blood, native GESDD with the Blood solver and direct native GELSD. Each of the first three paths also checks 112 pseudoinverses against the four Moore–Penrose identities and known solutions. Time fresh solves and factor reuse separately.
- 672 refined systems per provider, including both LU orientations and both Cholesky triangles. Report componentwise backward error and iteration counts for every RHS. Compare plain f32 and f64 with same-precision and mixed refinement. Independently recompute 148 backward errors using exact rational arithmetic.
- Both precisions at orders 64, 256 and 512 for lower POTRF, GETRF, GETRS for A and Aᵀ, GESV and GEQRF. Pivoted GEQP3 uses 64, 128 and 256. Each provider, size and precision runs in a fresh process with three warmups and 11 samples. One numerical library thread is requested. Performance is reported without a fixed speed threshold.

### Reading the results

Open the workflow summary for pass counts, worst and median reconstruction errors, percentage of tolerance consumed, timing ratios, peak memory and allocation counters. Download each platform's artifact for the detailed measurements. Successful jobs retain these files for 30 days.

| File | Contents |
|---|---|
| `summary.md` | Human-readable job summary |
| `results.json` | Commit, runner, CPU, compiler, provider, linked libraries, suite counts, elapsed times, executable sizes, individual residuals and raw timings |
| `accuracy.csv` | 1,488 residuals with order, seed, stride, triangle, precision and tolerance |
| `solves.csv` | 672 solution and residual checks with order, precision, triangle, RHS count, padding and tolerance |
| `lu.csv` | 1,296 LU observations with routine, dimensions, RHS count, padding, pivoted reconstruction or solve residual, solution error and tolerance |
| `qr-panel-accuracy.csv`, `qr-panel-fits.csv` | 328 QR cases and 224 least-squares fits using QrPanel |
| `qr-panel-timings.csv`, `qr-panel-samples.csv` | 12 comparisons against scalar and native QR, with 132 raw panel samples |
| `qr.csv` | 656 QR records with shape, pivoting, dependence, precision, stride and four errors |
| `fits.csv` | 448 fits with rank, solution error and stationarity |
| `svd.csv` | 1,280 thin SVD checks for geometric, repeated, rank-deficient and zero spectra |
| `svd-range.csv` | 4,500 f64 checks with scale factors from 10⁻³⁰⁰ to 10³⁰⁰ |
| `svd-timings.csv`, `svd-samples.csv` | 40 SVD configurations and 440 timed calls, including allocation and memory statistics |
| `eigen.csv` | 5,760 symmetric input records and 11,520 SYEVD calls with six accuracy checks |
| `eigen-comparison.csv` | 32 scalar and SIMD comparisons covering 24,984 output elements |
| `eigen-timings.csv`, `eigen-samples.csv` | 60 configurations and 660 timed SYEVD calls, including allocation and memory statistics |
| `rank-fits.csv`, `rank-pinv.csv` | 896 solves with expected ranks and 336 pseudoinverses with five residuals each |
| `rank-timings.csv`, `rank-samples.csv` | 84 configurations and 924 timed calls, separating factorization plus solve from factor reuse |
| `refine-columns.csv` | 2,688 RHS columns with starting and final backward error, steps, retry status, forward error and residual |
| `refine-reference.csv` | 148 checks on binary inputs with exact rational solutions and backward errors |
| `refine-timings.csv`, `refine-samples.csv` | 120 configurations and 1,320 timed calls with five solve methods |
| `lu-panel-accuracy.csv`, `lu-rounding.csv` | 648 LU records for the panel provider and six pivot decisions from the rounding experiment |
| `lu-panel-timings.csv`, `lu-panel-samples.csv` | 12 GETRF and GESV comparisons with the scalar and native providers, plus 132 panel samples |
| `panel-accuracy.csv`, `panel-solves.csv` | 372 paired-precision cases and 336 solves for the single-thread panel provider |
| `panel-timings.csv`, `panel-samples.csv` | Six measurements alongside scalar and native medians, with 66 individual panel timings |
| `timings.csv` | 84 benchmark configurations with mean, median, standard deviation, quartiles, range, approximate GFLOP/s, speedup, numerical error, peak RSS, Blood allocation counts, bytes and copies |
| `samples.csv` | 924 timed calls for Cholesky, LU and QR in nanoseconds |
| `commands.log` | Command output, exit status and elapsed time for verification steps |

The SVD and symmetric eigenvalue ratios divide the two named median times on the same runner. The rank benchmark reports microseconds and records speedups relative to scalar Blood for the same job. Earlier factorization speedups divide pure Blood time by native time. Peak RSS includes the process, matrix setup and loaded libraries up to the final measured call. The counters cover Blood allocations only. Compare the raw samples before attributing a difference to the implementation. Hosted runners can vary across runs. An unavailable memory reading appears as `n/a`.

### Validation status

Version 0.14.0 was tested on Linux x86-64 with OpenBLAS and reference LAPACK. The panel QR, LU and Cholesky, all three pure SVD providers, all four pure symmetric eigenvalue providers, minimum-norm solve, pseudoinverse and portable refinement grids also ran in Chromium via WebAssembly. The [0.14.0 workflow](https://github.com/nsram/blood-lapack/actions/runs/53057264937) passed on Linux x64, Windows x64 and Apple Silicon. The local 0.15.0 Linux run passed check, lint, 88 VM tests and 160 native tests, including two additional runs of the native suite with heap guards. See [refinement accuracy, fallback and cost](docs/Refinement.md), [rank, NIST comparisons and performance](docs/Rank.md), [symmetric eigenvalue results](docs/Eigen.md), [SVD accuracy, independent references and performance](docs/SVD.md), [QR tests, NIST results and timings](docs/QR.md), [Blood integration notes](docs/Blood.md), [LU tests and measurements](docs/LU.md), [0.2.0 Cholesky measurements](experiments/blocked/README.md) and [0.1.0 validation notes](docs/Validation.md).

[Platform setup](docs/Platforms.md) · [Reference implementation](lapack/src/ref.blood) · [Native bridge](lapack/native/bridge.c)


## Quick start

Use [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) and a compatible Clang toolchain. Run from the directory containing `workspace.blood`.

```bash
blood run examples_portable.main --release
blood test checks_portable --engine vm
blood test checks_portable --engine native --release
blood run checks_portable.sweep.main --release
blood run checks_portable.solve.main --release
blood run checks_portable.lu.main --release
blood run checks_portable.qr.main --release
blood run checks_portable.svd.main --release
blood run checks_portable.svd_simd.main --release
blood run checks_portable.svd_fast.main --release
blood run checks_portable.eigen.main --release
blood run checks_portable.eigen_simd.main --release
blood run checks_portable.eigen_fast.main --release
blood run checks_portable.eigen_ql.main --release
blood run checks_portable.eigen_compare.main --release
blood run checks_portable.rank.main --release
blood run checks_portable.rank_simd.main --release
blood run checks_portable.refine.main --release
```

The example prints `L = [[2.0, 0], [1.0, 3.0]]`. The sweep prints JSON for 744 factorization checks. The solve program prints 336 Cholesky observations. The LU program prints 648 observations. The QR program emits 328 factorization and 224 fit records. Each SVD program emits 1,445 records. Each eigenvalue grid emits 1,152 records. On a machine with the [native dependencies](docs/Platforms.md) installed, run both providers together.

```bash
blood run examples_accelerated.main --release
blood test --engine native --release
blood run checks_accelerated.sweep.main --release
blood run checks_accelerated.solve.main --release
blood run checks_accelerated.lu.main --release
blood run checks_accelerated.qr.main --release
blood run checks_accelerated.svd.main --release
blood run checks_accelerated.eigen.main --release
blood run checks_accelerated.rank.main --release
blood run checks_accelerated.gelsd.main --release
blood run checks_accelerated.refine.main --release
```

The optional runner builds the examples, checks test counts, verifies the sweeps and writes a JSON report to standard output. Python 3 orchestrates verification and supplies a separate exact rational oracle. The measured solvers and timing loops run in Blood with the selected provider.

```bash
python3 tools/verify.py --portable-only
python3 tools/verify.py --guards --bench
```

Add `--browser` for the portable WebAssembly checks. Add `--gnu-time /usr/bin/time` with `--bench` on Linux to collect a second peak RSS measurement from GNU time for Cholesky, LU and QR. To reproduce the Actions checks on a suitably configured host, run `python3 tools/verify.py --ci`. It writes to `ci-results/`. Test executables live in a temporary directory.

## Refine a square solve

```blood
let a = [3.0f64]
let b = [0.0f64,1.0]
let x = [0.0f64,0.0]
let report = provide { lapack.LuRef } {
    lapack.drefine_lu(.NoTrans,1,2,a,1,b,2,mut x,2,.Mixed,lapack.drefine_options())?
}
```

The zero RHS needs no correction. The other solution approaches 1/3. Inspect `report.columns[j].status` and `berr` for each column and `report.fallback` for a batch restart. Choose `.Double` to start in f64. The [refinement guide](docs/Refinement.md) explains how to interpret a small backward error on an ill-conditioned system.

## Solve with reusable SVD factors

```blood
let a = [1.0f64,1.0,0.0,1.5e-6]
let b = [0.0f64,1.5e-6]
let x = [0.0f64,0.0]
let f = provide { lapack.SvdRef } { lapack.dfactor_svd(2,2,a,2)? }
let truncated = lapack.dsvd_solve(f,1,b,1,mut x,1,1e-6)?
let full = lapack.dsvd_solve(f,1,b,1,mut x,1,1e-8)?
```

The first cutoff gives rank one. The second keeps both directions and overwrites X with approximately [−1, 1]. Both calls report the same `condition2`. Use `lapack.dspectrum(f.values,rtol)` to inspect a cutoff without solving. The [rank guide](docs/Rank.md) compares the two answers, explains the QR policy and shows how to select direct native GELSD.

## Compute signed eigenvalues and eigenvectors

```blood
let a = [2.0f64,0.0,3.0,2.0]
let w = [0.0f64,0.0]
let q = Vec.filled<f64>(4,0.0)
provide { lapack.EigenRef } {
    lapack.Eigen.dsyevd(.Lower,2,a,2,mut w,mut q,2)?
}
// The lower triangle specifies [[2,3],[3,2]]. w ≈ [-1,5].
// Column j of q corresponds to w[j]. Input a is unchanged.
```

Use `dsyevd_values(.Lower,2,a,2,mut w)` on the same service when the vectors are unnecessary. Choose `lapack.EigenSimd`, `lapack.EigenFast`, `lapack.EigenQl` or `lapack.native.Sys, lapack.native.EigenLive` at the provider boundary. See [storage, accuracy and benchmarks](docs/Eigen.md).

## Compute a thin SVD

```blood
let a = [3.0f64,0.0,4.0,0.0,0.0,2.0]
let values = [0.0f64,0.0]
let u = Vec.filled<f64>(6,0.0)
let vt = Vec.filled<f64>(4,0.0)
provide { lapack.SvdRef } {
    lapack.Svd.dgesdd(3,2,a,2,mut values,mut u,2,mut vt,2)?
}
// values ≈ [5, 2]. A stays unchanged. U is 3×2 and VT is 2×2.
```

Select `lapack.SvdSimd` for four-lane operations, `lapack.SvdFast` for fused rotations and reductions, or `lapack.native.Sys, lapack.native.SvdLive` for the system library. The [SVD guide](docs/SVD.md) explains how to interpret small singular values.

## Fit a line with QR

```blood
let a = [1.0f64,0.0,1.0,1.0,1.0,2.0,1.0,3.0]
let b = [1.0f64,2.0,2.0,5.0]
let x = [0.0f64,0.0]
let rank = provide { lapack.QrRef } {
    lapack.dleast_squares(4,2,1,a,2,b,1,mut x,1,1e-12)?
}
// rank = 2. Intercept ≈ 0.7, slope ≈ 1.2, residual sum of squares ≈ 1.8.
```

Choose `lapack.QrPanel` for the optimized pure Blood path or `lapack.native.Sys, lapack.native.QrLive` for native QR. The [QR guide](docs/QR.md) explains the relative diagonal cutoff, the minimum-norm step and a case where LAPACK GELSY gives a different rank.

## Solve a general system

```blood
let a = [0.0f64, 2.0, 1.0, 3.0]
let piv = [0i32, 0]
let b = [4.0f64, 7.0]
provide { lapack.LuRef } {
    lapack.Lu.dgesv(2, 1, mut a, 2, mut piv, mut b, 1)?
}
// b now holds [1, 2]. A and piv contain the reusable factorization.
```

For single-thread packed LU, use `provide { lapack.LuPanel }`. For native LU, use `provide { lapack.native.Sys, lapack.native.LuLive }`. The [LU guide](docs/LU.md) explains pivot order, transpose solves, numerical limits and the experimental blocked provider.

## Factor once and solve with Cholesky

```blood
let a: [f64; 4] = [4.0, 0.0, 2.0, 5.0]
let b: [f64; 4] = [2.0, 14.0, -3.0, 19.0]
provide { lapack.Ref } {
    lapack.Lapack.dpotrf(.Lower, 2, mut a, 2)?
    lapack.Lapack.dpotrs(.Lower, 2, 2, a, 2, mut b, 2)?
}
// B now contains X = [[1, 2], [-1, 3]]. A retains its factor.
```

For the accelerated version change the provider to `provide { lapack.native.Sys, lapack.native.Live }`. A native client declares `Dep { name: "lapack.native", allow_ffi: true }` alongside `Dep { name: "lapack" }`. See the complete [portable](examples/portable/src/main.blood) and [accelerated](examples/accelerated/src/main.blood) examples and their manifests. No native numerical code is linked into the portable executable.

### Cholesky solve contract

`spotrs` and `dpotrs` accept `(triangle, n, nrhs, factor, lda, mut b, ldb)`. Supply a Cholesky factor in the selected triangle. Each column of the row-major n × nrhs matrix B is a right-hand side. For nonempty B, `ldb >= nrhs`, the minimum span is `(n−1)*ldb + nrhs` and `n*ldb` must fit a signed 32-bit integer. Both empty orders and zero RHS counts return immediately.

The factor is read-only. A nonpositive diagonal yields `InvalidFactor` with a one-based index. `NonFiniteRhs` uses zero-based coordinates. Layout and input checks precede writes. A numerical failure can leave B partially updated. The pure implementation uses two triangular solves. Native LAPACK receives a transposed view of the factor and a packed column-major RHS when necessary. A contiguous single RHS needs no packing.

**Upgrading.** From 0.5.0, the new `lapack.Eigen` service reuses `Triangle` and `Error`. Existing provider interfaces are unchanged. From 0.4.0, the SVD service is independent of existing providers. Exhaustive matches on `lapack.Error` need `NoConvergence`. From 0.3.0, existing provider interfaces stay unchanged. Exhaustive error matches need `InvalidQrShape`, `NonFiniteTau` and `InvalidTolerance`. From 0.2.0, existing Cholesky providers keep their interface. Exhaustive matches on `lapack.Error` need `Singular` and `InvalidPivot`. From 0.1.0, custom Cholesky providers also need both POTRS methods and matches need `InvalidFactor` and `NonFiniteRhs`.

## Cholesky storage and errors

- The matrix uses row-major storage with element offset `i*ld + j`. Pass a mutable slice of `f32` or `f64`, the matrix order `n` and the leading dimension `ld` in elements. The caller chooses `.Lower` for A = LLᵀ or `.Upper` for A = UᵀU. The selected triangle is the sole input and is replaced by its factor. The opposite triangle and any padding remain untouched. Symmetry is implicit.
- Zero order is a successful no-op. For nonzero order require `ld >= n` and at least `(n−1)*ld + n` entries. `lapack.required_len` computes that span with checked arithmetic. Both providers also enforce `n*ld <= 2,147,483,647` to bound rectangular indexing in LP64 implementations. This deliberately conservative cap is separate from the span calculation.
- Layout errors are `InvalidLeadingDim`, `BufferTooSmall` and `DimensionOverflow`. The complete selected triangle is checked for finite values before any write. `NonFinite` reports a zero-based row and column. These validation errors leave the input unchanged.
- `NotPositiveDefinite` reports the first failing leading minor, starting at one. `ArithmeticFailure` covers nonfinite arithmetic detected by the pure provider. The native provider interprets LAPACK's `INFO` and reports unexpected codes as `Backend`. Discard the selected triangle after a numerical or backend failure. Keep an input copy if the original is needed.
- The reference f32 routines accumulate products in f64 and round each stored entry to f32. Native kernels can round differently, especially near singularity. Success alone does not establish good conditioning.

## Package map and scope

| Location | Responsibility |
|---|---|
| `lapack/src` | Services, types, validation, pure implementation and shared rotation, TRSM and SYRK kernels |
| `lapack/native` | Optional provider, restricted foreign symbols, platform links and C adapter |
| `tests/shared` | Provider-independent examples, failure cases, reconstruction, sweep and timing |
| `checks` | Provider wiring, cross-provider comparison and runnable test entry points |
| `examples` | Minimal clients showing both dependency declarations |
| `tools` | Optional test orchestration and in-browser execution |
| `experiments/qr` | QR profiling, timing controls, pivot stress tests and a cancellation example |
| `experiments/lu` | Single-thread LU benchmarks, pivot decisions and code generation |
| `experiments/scaling` | Cholesky analysis and the single-thread native profiler |
| `experiments/blocked` | Opt-in blocked Cholesky, LU and QR, benchmark script and Linux measurements |

This release covers real Cholesky, partial-pivoting LU, QR, least squares, thin SVD, spectral condition numbers, pseudoinverses, iterative refinement for square solves and real symmetric eigendecomposition. Full singular-vector bases, nonsymmetric and generalized eigenproblems, condition estimates from LU or Cholesky factors, forward-error bounds and a GELSY-compatible rank policy remain outside its scope. For least squares, forming normal equations and then applying Cholesky can square the condition number.

This source archive includes no vendor binaries, SDK headers or upstream datasets. No distribution license has been selected for the new code.
