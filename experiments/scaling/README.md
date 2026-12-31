# Where single-thread Cholesky spends its time

blood-lapack 0.9.0 · Blood 0.0.28 · Linux x86-64 · [measurements, hashes and raw samples](linux-x64.json)

## What changed

[Panel](../../lapack/src/panel.blood) is an opt-in Blood provider for real Cholesky. The existing [Ref](../../lapack/src/ref.blood) computes a dot product for each factor entry. The panel code packs the completed row prefixes for up to 16 new columns. One previously computed coefficient then updates 16 independent entries of a local row. Each entry sees exactly the same increasing k order as the scalar loop. A short triangular solve finishes the row within the panel. Both precisions accumulate in f64. Single precision rounds each factor entry before using it in later updates.

The two triangles share the same logical lower view. A short final panel writes just the active entries. Validation precedes writes. A row that overflows in an early panel can have a larger index than a bad pivot in a later panel. In this case the algorithm finishes the preceding rows first to preserve the scalar error priority. As with Ref, a numerical failure can leave a partial factor. The partial contents can differ.

For n ≤ 32 the new provider delegates to Ref. For larger orders it allocates one packed vector of 16 × n f64 values and uses a local 16-element row. At n = 512 the vector payload is 64 KiB. POTRS uses the existing reference solves. No panel call invokes an external numerical library.

## One matrix, one thread

Median milliseconds for f64 lower POTRF. Five rounds per configuration, three warmups and 11 samples per process, rotating order. Each cell is the median of the five round medians. The process was pinned to logical CPU 3 on a shared AMD EPYC 9V74. The first six rows use the same order of subtraction for each entry. The BLAS and vendor paths may round differently.

| Implementation | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|
| Scalar Blood | 0.236 | 2.963 | 27.805 | 215.343 |
| Comparable scalar C | 0.199 | 2.171 | 22.379 | 200.485 |
| C with extra index checks | 0.286 | 2.925 | 25.498 | 226.701 |
| Blood with equal-length prefix slices | 0.217 | 2.200 | 23.121 | 191.045 |
| Blood rank-one updates | 0.095 | 0.764 | 5.939 | 49.158 |
| Same update with explicit f64x4 | 0.165 | 1.601 | 16.166 | 111.467 |
| Blocked, release Blood BLAS | 0.403 | 3.738 | 32.092 | 262.746 |
| Blocked, newer Blood BLAS snapshot | 0.115 | 0.820 | 6.328 | 45.030 |
| **Panel, width 16** | **0.122** | **0.771** | **4.452** | **30.504** |
| Native LAPACKE / OpenBLAS | 0.054 | 0.366 | 2.783 | 14.559 |

At 512 the scalar gap was 9.99×. A C loop with the same recurrence took 22.38 ms, still 8.04× the native time. Packing and changing the order of independent work in Blood cut 27.81 ms to 4.45 ms. The native library remained 1.60× faster. At 1024 the corresponding gap fell from 14.79× to 2.10×. All versions remain cubic. These controls do not isolate a universal cost of checked indexing, SIMD or the implementation language.

The input is `contract.design(n,7661)`. Timings exclude input restoration and correctness checks. The C controls check the dimensions and selected input triangle. Their complete outputs were compared byte for byte with Ref at each order. The prefix and rank-one controls check all factor bits after every call. The standard timing programs check reconstruction outside the timer. Additional panel bit checks use the independent grid below. Native timings include validation and the existing bridge. Host variability is substantial. At 512, panel round medians ranged from 3.45 to 5.56 ms and native medians from 2.20 to 4.18 ms.

## Following the native call

Our [C bridge](../../lapack/native/bridge.c) gives LAPACKE a column-major view of row-major storage. Lower becomes upper. The [LAPACKE work wrapper](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/LAPACKE/src/lapacke_dpotrf_work.c) can call `dpotrf_` directly. Linux loader bindings resolved that call to the OpenBLAS build of `liblapack.so.3`. The one-thread [POTRF dispatcher](https://github.com/OpenMathLib/OpenBLAS/blob/8795fc7985635de1ecf674b87e2008a15097ffab/interface/lapack/potrf.c#L113-L136) selects [the upper single-thread routine](https://github.com/OpenMathLib/OpenBLAS/blob/8795fc7985635de1ecf674b87e2008a15097ffab/lapack/potrf/potrf_U_single.c#L108-L184). It factors diagonal blocks recursively, packs panels, solves triangular systems and updates the remaining symmetric matrix. The [SYRK kernel](https://github.com/OpenMathLib/OpenBLAS/blob/8795fc7985635de1ecf674b87e2008a15097ffab/driver/level3/syrk_kernel.c) uses GEMM for rectangular work.

[The Linux sampler](profile.c) calls the same bridge on the same matrix, using one OpenBLAS thread. A 1 ms process CPU timer records the instruction address only while the bridge runs. Symbols are resolved afterward. These are approximate sample shares, separate from benchmark timing.

| n | Calls | Samples | GEMM kernel | TRSM kernel |
|---:|---:|---:|---:|---:|
| 128 | 16,000 | 272 | 76 (28%) | 128 (47%) |
| 512 | 1,000 | 626 | 324 (52%) | 167 (27%) |
| 1024 | 200 | 730 | 526 (72%) | 118 (16%) |

The remainder includes packing, smaller kernels and unresolved addresses. OpenBLAS reported `Cooperlake` on this AMD machine. That is the chosen kernel family. The actual `dgemm_kernel_COOPERLAKE` symbol contained `vfmadd231pd` with ZMM registers. Its [source](https://github.com/OpenMathLib/OpenBLAS/blob/8795fc7985635de1ecf674b87e2008a15097ffab/kernel/x86_64/dgemm_kernel_16x2_skylakex.c#L130-L141) uses multiple accumulators. Blood's x86-64-v3 release used narrower vectors and separate multiply and subtract operations. Fused arithmetic can change the last bits. The experiment cannot assign a share of the remaining gap to any single instruction.

For Windows, the inspected OpenBLAS 0.3.34 DLL exports `LAPACKE_dpotrf_work` and `dpotrf_`. Its [tagged upper driver](https://github.com/OpenMathLib/OpenBLAS/blob/e0166008be8e466242aa76b2ff75ce3f0fbf574a/lapack/potrf/potrf_U_single.c) and SYRK source matched 0.3.29 byte for byte. The build rules differ. We have no runtime trace of the Windows kernel. For macOS, the bridge calls `dpotrf_` through Accelerate. We have no implementation-level evidence about Apple's kernels. No OpenBLAS source was copied into the Blood package.

## What the compiler did

Only the panel width and its array literals changed in the following controls.

| Width | 128 | 256 | 512 | 1024 |
|---:|---:|---:|---:|---:|
| 8 | 0.118 | 0.817 | 4.571 | 37.738 |
| 16 | 0.122 | 0.771 | 4.452 | 30.504 |
| 32 | 0.427 | 3.190 | 21.981 | 160.763 |
| 64 | 0.269 | 1.541 | 8.815 | 45.690 |

The 16-wide `dpanel` assembly contained four packed multiply sites and three scalar ones. The 32-wide build had zero packed and 33 scalar sites. Clang emitted 12 versus 65 spill comments across the two functions. These are static counts. They motivate looking at loop unrolling, register pressure and vectorization together. Other CPUs can favor another width.

A second experiment compiled identical Blood-generated LLVM IR twice, changing only automatic vectorization flags. At 512, disabling the loop and SLP vectorizers increased the ordinary right-looking update from 7.365 to 23.153 ms, a factor of 3.14. The prefix dot-product version changed from 18.153 to 18.682 ms. The explicit f64x4 update took 14.910 ms with default flags. The generated automatic loop updated four groups of four doubles per iteration. The explicit loop showed extra checks and one group at a time. This paired experiment concerns the [control loops](control.blood), separate from the panel width comparison.

## Reproduce on Linux x86-64-v3

Use [the normal build dependencies](../../docs/Platforms.md), Clang 19 and an available logical CPU. These optional scripts run outside CI. The comparison stages the [two hash-verified BLAS snapshots](../blocked/compare.py) in temporary workspaces. To run offline, pass `--release PATH` and `--upstream PATH` pointing to their respective `pkg/blas` directories.

```bash
taskset -c 3 python3 experiments/scaling/attribute.py --orders 128 256 512 1024 --rounds 5 --ir /tmp/potrf-ir > cost.json
taskset -c 3 python3 experiments/scaling/vectorize.py /tmp/potrf-ir/controls > vectors.json

clang -O3 -std=c11 experiments/scaling/profile.c lapack/native/bridge.c \
  -llapacke -Wl,--no-as-needed -l:liblapack.so.3 -lopenblas -lm -ldl -o /tmp/potrf-profile
ldd /tmp/potrf-profile
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 3 /tmp/potrf-profile 1024 200 | sort | uniq -c | sort -nr
```

Use the Linux OpenBLAS pthread build for profiling. Keep the full sample counts for the denominator. For compiler inspection, find the `.ll` file defining `dpanel` under `/tmp/potrf-ir/panel` and run Clang with `-S` and the flags on the `cflags:` line in `MANIFEST.txt`. In a scratch copy change `PANEL` and both literal array lengths and repeat counts from 16 to 32. Re-emit with `blood build checks_portable.panel_timing.main --release --emit ir -o /tmp/potrf-ir/panel32`. The same procedure isolates the width change. [Blood #863](https://github.com/anomalyco/blood/issues/863) tracks named array lengths.

## Acceptance checks

The normal verifier checks both triangles and precisions, three seeds, two strides, 31 orders and 336 solves. Of 744 factor comparisons, 408 use the panel path. The others use the small-order fallback. All 9,762,576 compared storage elements matched Ref bit for bit on Linux and Chromium WebAssembly, including NaN guards and padding. The test grid also reconstructs the input independently and applies the original `50 n ε` limit. The [failure tests](../../checks/portable/src/panel_tests.blood) check a one-pivot sign change, error priority and complete validation before mutation. Timing is informational.
