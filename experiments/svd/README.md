# Why combine a rotation with three reductions?

blood-lapack 0.12.0 · Blood 0.0.28 · [Linux timings, checks and source hashes](linux-x64.json) · [Native sources and CPU profiles](native.md)

In 0.5.0, the four-lane Blood SVD was already faster than scalar Blood. A large gap remained to native LAPACK. We first checked how much the choice of algorithm alone could matter. On a dense 128 × 128 f64 matrix, switching from DGESDD to DGESVJ in the same Linux library increased the median driver time from 2.29 to 13.11 ms. Both produced thin singular vectors. DGESVJ and Blood both use one-sided Jacobi. DGESDD reduces the matrix to bidiagonal form and uses divide and conquer.

## Keep the arithmetic and reduce repeated reads

[DGESVJ](native.md#what-the-source-and-samples-show) can update the lengths algebraically and remeasure after cancellation. Our [SIMD reference](../../lapack/src/svd_core.blood) recomputes lengths from the rotated entries every time. Repeated measurement protects weak directions, but two separate norm calls reread both columns. At order 128, 54.7% of the native Jacobi samples were in modified rotations and scaled additions. We tried doing more work while the pair was already in registers.

The [new sweep](../../lapack/src/svd_fast.blood) keeps the original cyclic sequence. With p fixed and q increasing, the two outputs of a rotation are x′ = c(x − t y) and y′ = c(t x + y). Compute three independent sums while writing them.

1. Accumulate x′² and y′² in separate four-lane f64 vectors. Preserve the reference addition tree and process zero to three remaining entries in order. If either sum overflows or falls to 10⁻²⁸⁰ or below, recheck that column with the original range-aware routine.
2. Accumulate x′ times the next column. That column is untouched until the next pair. Consume the saved dot only at that pair and only when the product of lengths is finite and above 10⁻²⁸⁰. Otherwise use the existing cosine calculation.
3. A skipped rotation invalidates the saved value. At the last q, the extra read uses the in-bounds x offset and its result is discarded. The right singular vectors receive the same rotation without the three sums.

Both precisions still work in f64, use the same convergence test and 64-sweep cap, and share scaling, sorting, normalization and output checks. No new FFI or heap workspace is required. The control programs are outside the package.

## Public call times

Median milliseconds on one logical CPU of an AMD EPYC 9V74. The [timing harness](../../tests/shared/src/svd_timing.blood) uses the same dense design for all providers. Include input validation, packing, internal allocations and output writes. Exclude matrix generation and the final check of reconstruction and both bases. The f32 native call runs SGESDD in f32.

| Type | m × n | Scalar | SIMD | Fast | Native GESDD | Scalar / fast | SIMD / fast | Fast / native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | 16×16 | 0.0730 | 0.0469 | 0.0371 | 0.0297 | 1.97× | 1.26× | 1.25× |
| f32 | 128×32 | 1.8230 | 0.7195 | 0.4340 | 0.1544 | 4.20× | 1.66× | 2.81× |
| f32 | 32×128 | 2.1177 | 0.7555 | 0.3882 | 0.2256 | 5.46× | 1.95× | 1.72× |
| f32 | 64×64 | 5.2585 | 2.2779 | 1.4183 | 0.3452 | 3.71× | 1.61× | 4.11× |
| f32 | 128×128 | 50.6153 | 20.8329 | 11.3666 | 1.4033 | 4.45× | 1.83× | 8.10× |
| f64 | 16×16 | 0.0731 | 0.0462 | 0.0369 | 0.0361 | 1.98× | 1.25× | 1.02× |
| f64 | 128×32 | 1.9217 | 0.7796 | 0.3979 | 0.1869 | 4.83× | 1.96× | 2.13× |
| f64 | 32×128 | 2.0657 | 0.8522 | 0.4444 | 0.2315 | 4.65× | 1.92× | 1.92× |
| f64 | 64×64 | 5.3257 | 2.3578 | 1.5280 | 0.4508 | 3.49× | 1.54× | 3.39× |
| f64 | 128×128 | 46.3563 | 19.5062 | 12.9064 | 2.1739 | 3.59× | 1.51× | 5.94× |

Each table entry is the median of eight process medians. Each process warms up three times and measures 11 calls. Provider order rotates by one position each round. All four providers used the same pin and Clang 19.1.7. Native used Debian LAPACKE 3.12.1 and OpenBLAS 0.3.29 with one thread requested. Timings are specific to this shared Linux host.

The table uses the standalone run on logical CPU 3 after local verification. At 128 × 128 f64 the new provider ranged from 11.77 to 14.68 ms across rounds. The earlier run overlapped verification and gave 15.33 ms for the new provider versus 26.38 ms for SIMD. At this order Fast beat SIMD in all eight rounds of both runs for both precisions. The JSON retains both runs with all samples, including outliers. Each pure provider recorded three Blood allocations, 263,192 heap bytes and zero buffer copies at this size. The separate native-driver experiment excludes setup and uses CPU 2, so its absolute times have a different scope.

## What saved time

The [controls](controls.py) change only scratch copies. **Separate** uses the new sweep and rotation loops with the old norm calls and an ordinary dot for each pair. **Paired** accumulates lengths during the rotation. **Fast** also computes the next dot. The numbers below are a separate eight-round experiment with those four executables. Both intermediate builds passed the full accuracy grid and the direct bit checks before timing.

| 128 × 128 | SIMD ms | Separate ms | Paired ms | Fast ms |
|---|---:|---:|---:|---:|
| Dense f64 | 19.702 | 19.345 | 14.572 | 12.844 |
| Dense f32 | 22.417 | 23.010 | 15.674 | 13.199 |
| Identity f64 | 0.491 | 0.480 | 0.507 | 0.523 |

An untimed instrumented copy counted 12 sweeps on this dense input in each precision. There were 97,536 pair tests, 62,861 rotations and 62,036 uses of a saved dot. The identity needed one sweep, 8,128 tests and zero rotations. It exposes the cost of the additional control flow. Fast took about 6.5% longer than SIMD in this run. An earlier run gave essentially equal identity times. We keep the provider opt-in.

## Check the previous release directly

The [baseline script](baseline.py) rebuilt the pushed 0.11.0 commit with the same compiler. All 1,445 numerical observations matched for the old and current `SvdSimd` and for `SvdFast`. We also timed those three executables in rotating order for six rounds. Each cell below is a median of process medians in milliseconds, with the same three warmups and 11 calls per process.

| Type | n | 0.11.0 SIMD | 0.12.0 SIMD | 0.12.0 Fast | Previous / fast |
|---|---:|---:|---:|---:|---:|
| f32 | 128 | 19.939 | 20.858 | 11.936 | 1.67× |
| f64 | 128 | 19.247 | 19.258 | 11.393 | 1.69× |
| f64 | 256 | 166.099 | 161.414 | 91.771 | 1.81× |

The table uses the standalone run. The JSON also records an earlier comparison that overlapped the blocked BLAS regression suite. Neither set of measurements establishes portable performance thresholds.

## Accuracy and scope

- All four implementations passed 320 known-spectrum tests and 1,125 scaled outer products each. The new provider's worst relative reconstruction errors on the known spectra were 5.61 × 10⁻⁸ for f32 and 8.72 × 10⁻¹⁵ for f64. We also check orthogonality, repeated subspaces, input preservation and output padding.
- On Linux and independently in Chromium, [184 direct comparisons](../../tests/shared/src/svd_compare.blood) with `SvdSimd` matched 545,616 output slots including guards. A separate [stress test](stress.blood) matched 2,048 additional cases covering both precisions, dimensions 2 through 33, gaps between rotations and scalar tails. Bit agreement is specific to these arithmetic paths and inputs.
- The [100-digit check](../../tools/svd_reference.py) compared ten rounded inputs per provider. The two SIMD paths had the same measured errors. For f64 the relative error in the smallest singular value was 1.10 × 10⁻¹⁶ on the weak pair and 2.56% on Hilbert 12. See the [range and solve examples](../../docs/SVD.md#fused-jacobi-in-0120).
- The 78 portable VM tests, 144 Linux release tests, both heap guards, a separate reference LAPACK build and 16 Chromium modules passed. The Windows x64 and Apple Silicon cross-checks compiled 35 grid objects and 36 timing objects each. A Windows bridge link probe resolved all 24 exports. Neither target ran natively here.

## Reproduce

Use the [platform instructions](../../docs/Platforms.md) and an available logical CPU. The timing scripts set single-thread library variables. The baseline comparison needs a checkout of the previous commit. The reference script requires mpmath 1.3.0. See [native instructions](native.md#reproduce) for the separate LAPACK comparison.

```bash
set -e
python3 tools/verify.py --ci --bench --browser
python3 tools/svd_reference.py --fast > /tmp/svd-reference.json
taskset -c 3 python3 tools/svd.py --fast --rounds 8 > /tmp/svd-rounds.json
taskset -c 3 python3 experiments/svd/controls.py > /tmp/svd-controls.json
work=$(mktemp -d)
mkdir "$work/previous"
git archive 6050ee3642726b49491b3f8aa4f0288011a82a54 | tar -xf - -C "$work/previous"
taskset -c 3 python3 experiments/svd/baseline.py "$work/previous" > /tmp/svd-baseline.json
cp -r workspace.blood lapack tests examples checks "$work/"
cp experiments/svd/stress.blood "$work/tests/shared/src/"
(cd "$work" && blood test contract -k 'SVD lookahead' --engine native --release)
```

### Inspect the generated loop

In the same Bash shell, emit release IR and use the flags in its manifest. Look for two packed input loads, the third operand read by a packed multiply, two stores and three accumulators. In this build Clang inlined `turn` into the SVD Jacobi routine. The common routine contains both the original and optimized paths. The same assembly can appear in both executables.

```bash
dir="$work/ir"
blood build checks_portable.svd_fast_timing.main --release --emit ir -o "$dir"
read -r -a flags <<< "$(sed -n 's/^cflags: //p' "$dir/MANIFEST.txt")"
shard=$(grep -l '^define .*\.svd\.fast_sweep\$' "$dir"/*.ll | head -1)
clang "${flags[@]}" -S "$shard" -o "$work/svd.s"
sed -n '/^blood.*\.svd\.jacobi.*:/,/^\.Lfunc_end/p' "$work/svd.s" > "$work/jacobi.s"
grep -nE 'vaddpd|vsubpd|vmulpd|__blood_trap_bounds_check' "$work/jacobi.s"
```

On x86-64-v3 with floating-point contraction off, the four-entry loop contained seven packed multiplies, four packed additions and one packed subtraction. The same loop contained nine conditional branches to six trap blocks, three for index overflow and three for load bounds. These are static code counts. We did not measure how much time would be saved by proving the bounds once.
