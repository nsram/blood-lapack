# Where the symmetric eigensolver spends its time

**0.13.0 · one CPU · 31 December 2026.** In the original [0.6.0 study](../../docs/Eigen.md#timings-for-060) our SIMD Jacobi method took about ten times as long as native LAPACK for f64 eigenvectors at order 128. We asked three questions on the same dense input.

1. **Can memory access explain the gap?** Gathering one pivot row and delaying independent updates gave a 1.36× speedup with vectors at 128. The results matched the earlier SIMD implementation bit for bit on a separate grid.
2. **How much does the algorithm matter?** Reducing to tridiagonal form and solving with shifted QL gave an 8.82× speedup over the same SIMD baseline. The new method changes rounding and needs more workspace.
3. **Does explicit SIMD still help?** Yes. In a separate control, changing only the QL basis update to an ordinary loop increased full vector time from 1.56 to 2.94 ms. Clang generated a vector loop for the ordinary version. [Counters](#did-the-vector-loop-run) showed that the program took its scalar fallback every time.

See [raw timings, peak memory, accuracy and source hashes](linux-x64.json), [native profiling](native.md), [the service contract](../../docs/Eigen.md) and [notes for Blood maintainers](../../docs/Blood.md#what-changed-the-eigenvalue-timings).

## Same public interface

AMD EPYC 9V74, Linux x86-64, CPU 3, Blood 0.0.28 (#de7e0ab5), Clang 19.1.7, LAPACKE 3.12.1 and Debian OpenBLAS 0.3.29 pthread. We requested one library thread. Each cell is the median of ten round medians in **milliseconds**. Each process ran three warmups and eleven timed [public calls](../../tests/shared/src/eigen_timing.blood). We rotated the starting provider each round and alternated the job order. Values excludes Q. Vectors includes both values and Q. Costs include validation, allocation, layout conversion, computation and output. Matrix generation and the final accuracy check are outside the timer.

| Type | n | Job | Scalar | SIMD | Fast | QL | Native | SIMD / Fast | SIMD / QL | QL / native |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | 16 | values | 0.0279 | 0.0269 | 0.0284 | 0.0086 | 0.0088 | 0.95× | 3.11× | 0.99× |
| f32 | 16 | vectors | 0.0405 | 0.0328 | 0.0299 | 0.0101 | 0.0186 | 1.10× | 3.26× | 0.54× |
| f32 | 64 | values | 1.6416 | 1.5202 | 0.9760 | 0.1277 | 0.1000 | 1.56× | 11.90× | 1.28× |
| f32 | 64 | vectors | 2.8823 | 1.9613 | 1.3689 | 0.2461 | 0.2322 | 1.43× | 7.97× | 1.06× |
| f32 | 128 | values | 11.7855 | 9.9040 | 6.9989 | 0.6199 | 0.3832 | 1.42× | 15.98× | 1.62× |
| f32 | 128 | vectors | 21.8740 | 13.8184 | 10.5687 | 1.7198 | 0.8527 | 1.31× | 8.04× | 2.02× |
| f64 | 16 | values | 0.0282 | 0.0270 | 0.0287 | 0.0087 | 0.0103 | 0.94× | 3.11× | 0.84× |
| f64 | 16 | vectors | 0.0408 | 0.0325 | 0.0301 | 0.0102 | 0.0216 | 1.08× | 3.19× | 0.47× |
| f64 | 64 | values | 1.5609 | 1.4957 | 0.9780 | 0.1277 | 0.1270 | 1.53× | 11.71× | 1.01× |
| f64 | 64 | vectors | 2.8425 | 1.8954 | 1.4268 | 0.2261 | 0.3102 | 1.33× | 8.38× | 0.73× |
| f64 | 128 | values | 12.3224 | 10.1549 | 7.0429 | 0.6163 | 0.6033 | 1.44× | 16.48× | 1.02× |
| f64 | 128 | vectors | 22.5365 | 14.4055 | 10.5849 | 1.6328 | 1.3695 | 1.36× | 8.82× | 1.19× |

These are dense matrices with one deterministic indefinite spectrum per size. The f64 QL values-only medians at 128 ranged from 0.559 to 0.699 ms across rounds. The small difference from native at this order is within the observed variation. The clearer comparison is the change from 10.15 ms in Jacobi to 0.62 ms in QL. At n = 16 tiled Jacobi actually cost more than SIMD Jacobi for values. The f32 Blood paths work internally in f64 while SSYEVD works in f32. Treat the f32 comparison as a choice between providers with different arithmetic. We retained the earlier measurements that overlapped verification in `earlier` and `earlier_controls`. The tables use the subsequent separate runs.

### Workspace

| f64 at 128 | Values heap bytes | Allocations | Vectors heap bytes | Allocations |
|---|---:|---:|---:|---:|
| Scalar or SIMD | 66,056 | 1 | 197,136 | 2 |
| Fast | 67,080 | 1 | 198,160 | 2 |
| QL | 133,144 | 3 | 264,224 | 4 |
| Native wrapper | 166,948 | 4 | 402,996 | 4 |

These are maximum Blood heap counters per timed call. They exclude external allocations. Peak RSS in the JSON includes setup. No pure path reported a buffer copy. The counters do not count explicit element assignments such as gathering the pivot row.

## What changed

**Keep the arithmetic.** [EigenFast](../../lapack/src/eigen_fast.blood) keeps the packed triangle and appends one n-element f64 row. For fixed pivot p, gather its row once. Rotate contiguous prefixes of that row and row q in groups of four lanes. The redundant pivot slot is overwritten. Within a batch of up to eight q pivots, immediately update every entry needed to decide the next pivot. Record only active rotations. For each pair of later rows, replay the rotations in order before starting the next batch. The rows are independent. The rotations on any one row are ordered. The three local arrays have 192 bytes of logical payload.

**Change the arithmetic.** The selected triangle feeds a [Householder reduction](../../lapack/src/eigen_reduce.blood) inspired by [DSYTD2](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dsytd2.f). Compute a symmetric matrix-vector product and a symmetric rank-two update on the active submatrix. Reuse the unfinished tails of the diagonal and off-diagonal arrays as scratch. Only the vector job saves reflectors in the other half of the private matrix and forms Qᵀ. [Implicit QL](../../lapack/src/eigen_ql.blood) uses a Wilkinson shift, scaled rotations and a geometric split test. The two rows of Qᵀ being updated are contiguous. With values alone, each step touches only the tridiagonal arrays. The common driver unscales, sorts signed values and writes the results only after success.

**Native context.** The [source and phase study](native.md) compares two drivers on matching f64 inputs. Both reduce to tridiagonal form and use DSTERF for values alone. For vectors DSYEV uses DSTEQR, which can switch between QL and QR. The package calls DSYEVD, which uses DSTEDC and applies the saved reflectors. At 128, DSYEV spent 65% of sampled time in DLASR and took 2.77× as long as DSYEVD. Our Blood solver uses QL for both jobs. It has no direction switch, per-block rescaling or divide-and-conquer stage. The native-only control excludes allocation and conversion. Compare its two drivers with each other.

## Previous release and rotation control

[The control](controls.py) builds SIMD Jacobi from [0.12.0](https://github.com/nsram/blood-lapack/commit/dd24f577cd13feef7b6c0c18fae4faee6d6e74bf), the two new providers and a scratch copy of QL using only the elementwise loop in `rotate_basis`. It rotates the four programs over four rounds. It requires identical grid observations and timing errors within each pair, previous versus Fast and QL versus ordinary. All times are f64 milliseconds.

| n | Job | Previous SIMD | Fast | QL | QL ordinary loop | Previous / Fast | Previous / QL |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | values | 11.372 | 7.460 | 0.749 | 0.659 | 1.52× | 15.19× |
| 128 | vectors | 13.501 | 9.789 | 1.558 | 2.937 | 1.38× | 8.66× |
| 256 | values | 81.838 | 51.106 | 3.482 | 3.345 | 1.60× | 23.50× |
| 256 | vectors | 119.362 | 83.085 | 12.826 | 24.165 | 1.44× | 9.31× |

The ordinary-loop control only changes code used when computing vectors. The values-only spread gives a sense of measurement noise and possible code layout effects. At 128 and 256 the vector ratios were 1.89× and 1.88× respectively. Those measure the entire solve, including the unchanged reduction.

## Did the vector loop run?

Clang 19 generated both four-lane and scalar loop bodies for the ordinary source. To check execution, [a diagnostic](lanes.py) inserts counters in separate assembly builds and checks the total work. We discard their timings. Counts cover 14 calls per size, including warmups. Each packed iteration updates four pairs. These are only the rotations inside the QL chase. The separate two-by-two finish is unchanged.

| n | Rotations per call | Explicit packed iterations | Explicit scalar tail | Ordinary packed iterations | Ordinary scalar iterations |
|---:|---:|---:|---:|---:|---:|
| 127 | 18,349 | 7,963,466 | 770,658 | 0 | 32,624,522 |
| 128 | 18,634 | 8,348,032 | 0 | 0 | 33,392,128 |
| 256 | 70,928 | 63,551,488 | 0 | 0 | 254,205,952 |

At 128 all 260,876 ordinary rotations reached the second comparison in LLVM's vector memory check. None reached the packed body. The two source ranges are adjacent disjoint rows of a single mutable slice. This gives a concrete experiment for a checked pair of mutable spans. Test the trip counts at 127 as well as 128, preserve all range checks and verify the same numerical outputs. These counters describe one compiler and target combination. They do not establish which compiler transformation should change.

## Accuracy

- On Linux, the [grid](../../tests/shared/src/eigen_grid.blood) passed for five providers × 1,152 matrices × two jobs. The limit stayed at 50 n ε for the normalized errors, including reconstruction, orthogonality and the repeated-eigenspace projector. QL's largest f64 residual was 2.13 × 10⁻¹⁵. No f64 QL check consumed more than 2.06% of its limit.
- [Fast versus SIMD](../../tests/shared/src/eigen_fast_compare.blood) matched on 168 further inputs, including 5,792 value slots per job and 430,968 vector slots, with padding and guards. Chromium repeated this check. It is a within-target assertion. QL is checked by spectra, residuals and subspaces because valid bases can differ.
- The optional [reduction test](reduction_tests.blood) checked QᵀA = TQᵀ, orthogonality and both jobs' tridiagonal arrays for 110 inputs. A [fixed-seed stress test](stress.blood) passed on 2,048 additional f64 matrices through order 32 including random dense, tridiagonal, bipartite, rank-one, disconnected and graded inputs.
- [100-digit mpmath](../../tools/eigen_reference.py) checked nine matrices per precision, both jobs and five providers. With f64 diagonals 1 ± 2⁻²⁷ and off-diagonal 1, QL recovered the small root near −2⁻⁵⁵ using a compensated two-by-two determinant. The other paths returned zero. On the rounded f64 Hilbert matrix of order 12, QL gave 3.016 × 10⁻¹⁶ for a root near 1.06749 × 10⁻¹⁶. The relative error was 183% despite a whole-spectrum error of 5.70 × 10⁻¹⁶. Jacobi gave 1.38% relative error on this root. No provider guarantees relative accuracy near zero.
- The local Linux run passed 88 VM tests and 154 release tests, both heap guards, a second release run with reference LAPACK and 18 Chromium WebAssembly modules. The new grid and timing programs cross-compiled to objects for macOS arm64 and Windows x64. The Windows bridge link probe resolved 24 exports. Execution on both targets awaits CI.

## Reproduce

The following commands extract 0.13.0 to replay the historical SIMD loop. For the current checked row kernels see the [0.14.0 controls](../simd/README.md#reproduce). From the repository root with [the pinned compiler and dependencies](../../docs/Platforms.md), choose an available logical CPU. The high-precision run uses mpmath 1.3.0. The script for counting instructions assumes Linux x86-64, Clang 19 and the measured assembly pattern. It stops if it cannot identify the loops.

```bash
set -eu
work=$(mktemp -d)
mkdir "$work/previous" "$work/stress" "$work/release"
git archive e9828b1f8c63f78453cad4ea085d039899bc9f81 | tar -x -C "$work/release"
git archive dd24f577cd13feef7b6c0c18fae4faee6d6e74bf | tar -x -C "$work/previous"
cd "$work/release"
python3 tools/verify.py --ci --bench --browser
python3 tools/eigen_reference.py --fast > "$work/reference.json"
taskset -c 3 python3 tools/eigen.py --fast --rounds 10 > "$work/times.json"
taskset -c 3 python3 experiments/eigen/controls.py "$work/previous" --ir "$work/ir" > "$work/controls.json"
python3 experiments/eigen/lanes.py "$work/ir" > "$work/lanes.json"
cp -R lapack tests checks examples workspace.blood "$work/stress/"
cp experiments/eigen/reduction_tests.blood "$work/stress/lapack/src/"
cp experiments/eigen/stress.blood "$work/stress/tests/shared/src/"
(
    cd "$work/stress"
    blood test lapack -k 'tridiagonal similarity test' --engine native --release
    blood test contract -k 'dense and structured symmetric stress' --engine native --release
)
```

The two standalone eigenvalue scripts accept `--portable-only`. Omitting `--fast` keeps their original provider selection. CI always checks the two new layers. See the [native driver instructions](native.md#reproduce-on-linux) for the independent C experiment.
