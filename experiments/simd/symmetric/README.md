# Selected-triangle Level 2 kernels

The [symmetric reduction](../../../lapack/src/eigen_reduce.blood) needs two operations on a shrinking matrix. It computes a symmetric matrix-vector product, then changes the triangle with a symmetric rank-two update. The [shared kernels](../../../lapack/src/symmetric.blood) expose both in f32 and f64. EigenQl uses the f64 variants for both input types.

| Internal `lapack.kernels` functions | Operation |
|---|---|
| `ssymv`, `dsymv` | y ← α A x + β y |
| `ssyr2`, `dsyr2` | A ← A + α (x yᵀ + y xᵀ) on the selected triangle |

Each kernel uses row-major storage, an element leading dimension and positive vector increments. A strided vector is an n × 1 matrix view. A zero increment on a required vector reports `InvalidLeadingDim`. A zero order requires no storage. Zero α skips the inputs it would multiply, and zero β suppresses reads of the original y. The kernels check addressed spans before writing, allocate no workspace, use the input precision and propagate floating-point arithmetic without scanning for nonfinite inputs. The [tests](../../../lapack/src/symmetric_tests.blood) exercise both triangles, padding, exact minimum lengths, strides, tails, NaN guards and error paths.

## What helped

For SYMV, read each stored off-diagonal once. Its two contributions feed a dot product for the current output and an update to an earlier output. Traverse lower rows forward and upper rows backward, so a row's output is initialized before receiving those updates. With unit increments, four SIMD lanes compute both contributions. The changed reduction order can affect rounding.

For SYR2, restrict each slice to the selected row segment. The f64 kernel uses an ordinary loop over those spans. The f32 kernel processes eight values at a time and finishes with a scalar tail. The two storage choices gave quite different results on this host.

| Order 128 | Lower fallback µs | Lower unit µs | Ratio | Upper fallback µs | Upper unit µs | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| f32 SYMV | 9.875 | 2.970 | 3.33× | 10.155 | 2.804 | 3.62× |
| f64 SYMV | 10.260 | 3.004 | 3.42× | 10.216 | 3.105 | 3.29× |
| f32 SYR2 | 1.963 | 1.868 | 1.05× | 8.888 | 1.768 | 5.03× |
| f64 SYR2 | 3.080 | 2.970 | 1.04× | 10.146 | 3.270 | 3.10× |

Across orders 127, 128 and 256, the lower SYR2 ratios ranged from 0.96× to 1.05×. The upper ratios ranged from 3.10× to 5.67×. A useful compiler comparison needs **both** orientations, even when each visits the same number of contiguous entries. The fallback uses scalar source with normal compiler optimizations, including possible automatic vectorization. These kernel ratios do not measure an end-to-end gain over 0.13.0, which already had specialized local loops for lower-triangle f64.

## Validation and reproduction

[Measurements](linux-x64.json) were taken on a shared AMD EPYC 9V74, CPU 4, Linux x86-64, Blood 0.0.28 and Clang 19.1.7. [The harness](bench.py) builds temporary workspaces with identical strides of one. The control forces the general loop by disabling the unit-stride branch. Each ratio divides its time by the shipped kernel's time. We alternate process order for six rounds and take the median of round medians. Each [Blood process](bench.blood) runs three warmups and eleven measured calls. The timer encloses the checked call. Every output is checked outside the timer against an independent formula with exactly representable binary fractions. SYR2 alternates signs so the original data are restored every second call.

The optional previous-release check adds raw bits for both value arrays and Q to the existing EigenQl grid in scratch workspaces. On this Linux host, all 1,152 input observations and **1,104,000 output slots**, including padding and guards, matched [0.13.0](https://github.com/nsram/blood-lapack/commit/e9828b1f8c63f78453cad4ea085d039899bc9f81) byte for byte. The JSON includes the digest of those observations. This compares two implementations on one target.

From the repository root, select an available CPU and use the [pinned compiler](../../../docs/Platforms.md).

```bash
set -eu
previous=$(mktemp -d)
git archive e9828b1f8c63f78453cad4ea085d039899bc9f81 | tar -x -C "$previous"
blood test -k 'lapack.kernels.' --engine vm
taskset -c 4 python3 experiments/simd/symmetric/bench.py --previous "$previous" > symmetric.json
```

Omit `--previous` for kernel timings alone.
