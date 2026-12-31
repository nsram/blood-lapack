# Why QR needed two optimizations

blood-lapack 0.11.0 · Blood 0.0.28 · Linux x86-64 · [Raw timings, numerical results and source hashes](linux-x64.json)

The 0.4.0 experiment used matrix multiplication to apply groups of reflectors. That helped unpivoted QR with the newer BLAS. Pivoted QR still selected a column and updated the entire remaining matrix at each step. We wanted one portable provider for both operations, with an explicit test for changes to pivot order and least-squares results.

[Profiling the Linux library](native.md) suggested two different experiments. At order 512, 476 of 1,221 DGEQRF samples landed in the main GEMM kernel. In DGEQP3, 1,115 of 1,658 samples landed in matrix–vector kernels and their helpers. These measurements cover time inside the native bridge. The end-to-end timings below include public input validation, internal allocation and native layout conversion.

## Keep the update in row order

[QrPanel](../../lapack/src/qr_panel.blood) works on one Householder reflector at a time. It reuses [QrRef](../../lapack/src/qr_core.blood) to generate the reflector and handle extreme input ranges. In the [update](../../lapack/src/qr_ordered.blood), the leading entry of v is implicitly one. First compute w = τ vᵀ A, then subtract v w from A. Adjacent output columns are independent. Rows contribute to each dot product in their original order. Even for f32, products and sums use f64 and the updated entry rounds to f32 before the next step.

Two changes help the compiler. Row slices describe the contiguous part once, and one final finite scan checks the completed factor. The reference checks every updated element. Both validate before changing input. An infinite or NaN entry propagates to the output or triggers a reflector error. Range restoration still checks every rescaled entry. A caller must discard the working buffers after arithmetic failure. The precise time of that failure and intermediate writes may differ.

The **inner check** control adds the early exit to the new subtraction loop, keeping the slices and final scan. In the Clang 19.1.7 x86-64-v3 assembly, both builds contain four packed f64 additions in the projection loop. Only the version without the inner exit has four packed f64 subtractions in the vectorized update body. The checked version has a scalar subtraction. This holds for both input types. No explicit SIMD intrinsics or fast-math flags were required. At order 512 the f64 time increased from 18.93 to 55.06 ms when we put that check back. The comparison includes the cost of the check itself.

### GEQRF in milliseconds

| Type | n | QrRef | Inner check | QrPanel | Blocked A | Blocked B | Native | Ref / panel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | 64 | 0.235 | 0.156 | 0.078 | 0.361 | 0.108 | 0.077 | 2.99× |
| f64 | 64 | 0.211 | 0.150 | 0.065 | 0.334 | 0.124 | 0.072 | 3.26× |
| f32 | 256 | 13.782 | 7.475 | 2.308 | 19.446 | 2.206 | 1.148 | 5.97× |
| f64 | 256 | 11.459 | 7.026 | 2.545 | 19.017 | 3.996 | 1.690 | 4.50× |
| f32 | 512 | 99.239 | 56.320 | 18.005 | 161.205 | 16.734 | 6.426 | 5.51× |
| f64 | 512 | 94.506 | 55.062 | 18.927 | 206.615 | 25.673 | 11.530 | 4.99× |

The [blocked design](../blocked/src/qr.blood) uses a 16-column panel, SYRK, a triangular solve and two GEMMs. A uses [release BLAS](https://github.com/anomalyco/blood/tree/c3b7430d145ebedb7248e0b92a86780d14c8c211/pkg/blas). B uses the [second pinned BLAS snapshot](https://github.com/anomalyco/blood/tree/83a3253396092ecf9540ce71c9060b8f1b73ec12/pkg/blas). Both use the same compiler. B was faster than QrPanel for f32 at 256 and 512. QrPanel was faster for f64 at those orders. Neither portable path consistently matches native throughput.

Exploratory builds also tried packing trailing strips and combining the previous update with the next projection. Packing was costly for f64 and the fused loop gave no consistent benefit. We kept the simpler row update. The tables and raw data cover the final implementation and the named controls.

## Spend scaled norms on the right columns

Native DLAQPS maintains estimates between steps and refreshes unreliable norms. QrPanel uses a different way to limit the expensive work. It recomputes approximate squared lengths by reading the current matrix in row order after each pivot. The existing f64 work vector holds those sums. It then visits contenders in column order with the original scaled norm routine, updating the winner only on a strict increase. Fixed columns retain the existing priority and order.

- With at least four candidates and at most 65,536 remaining rows, keep all sums at or above 0.999999 times the largest. The one-part-per-million margin is deliberately wider than ordinary f64 summation error for this many nonnegative terms. For scale, 65,536 × 2⁻⁵² is about 1.46 × 10⁻¹¹.
- Outside these dimensions or if the largest sum is outside [10⁻²⁴⁰, 10²⁴⁰], compute every scaled norm. Capping each f64 magnitude at 10¹²⁵ before squaring keeps the estimate finite. A cap automatically triggers a full scan. All f32 magnitudes can be squared directly in f64.
- This is an engineering guard tested against QrRef. We have no proof of bitwise equivalence on all floating-point inputs. The screening margin has no role in the separate rank cutoff used by [least squares](../../docs/QR.md#least-squares-and-the-rank-decision).

A [two-row test](../../checks/portable/src/qr_panel_tests.blood) puts columns (1, 0) and (1, 2⁻²⁶) side by side. Their squared lengths differ by one f64 ulp. Both square roots round to 1. A direct comparison of sums would choose column two. The scaled tie check keeps column one.

### GEQP3 in milliseconds

| Type | n | QrRef | All scaled norms | QrPanel | Native | Ref / panel |
|---|---:|---:|---:|---:|---:|---:|
| f32 | 64 | 0.347 | 0.257 | 0.075 | 0.056 | 4.65× |
| f64 | 64 | 0.349 | 0.223 | 0.073 | 0.065 | 4.79× |
| f32 | 256 | 21.440 | 13.874 | 3.189 | 1.277 | 6.72× |
| f64 | 256 | 22.700 | 15.385 | 4.046 | 2.307 | 5.61× |
| f32 | 512 | 178.388 | 116.378 | 27.040 | 8.430 | 6.60× |
| f64 | 512 | 215.163 | 156.079 | 30.516 | 17.750 | 7.05× |

The **all scaled norms** control disables only the screen. The older blocked provider delegates GEQP3 to QrRef. At 512 in f64 the screen reduced the median from 156.08 to 30.52 ms. [A deliberate counterexample](ties.py) uses the f64 identity matrix at 256. All remaining columns tie and the reflectors do no work. QrPanel took 11.78 ms, QrRef 11.43 ms and the all-norm control 10.68 ms. The extra scan can cost time when it rejects few candidates.

## Where scalar agreement falls short

The [cancellation probe](rounding.py) reuses a 67 × 67 regression test. The first column begins with 0 followed by four ones, giving τ = 1 and four reflector tails of 1/2. In the probe columns the first updated entry is 1 − ((1 + M) − M). Its exact value is zero. The inputs are powers of two.

| Linux implementation | f32, M = 2²⁵ | f64, M = 2²⁵ | f32, M = 2⁵⁴ | f64, M = 2⁵⁴ |
|---|---:|---:|---:|---:|
| QrRef and QrPanel | 0 | 0 | 1 | 1 |
| Blocked A and B | 1 | 0 | 1 | 1 |
| Native OpenBLAS | 0 | 0 | 0 | 0 |

Widening preserves the unit at 2²⁵. Even f64 loses it at 2⁵⁴ in the scalar order. Linux OpenBLAS returned the exact value here. In [the LU example](../lu/README.md#one-pivot-two-outcomes) scalar order preserved a small pivot that the Linux library lost. Both cases are useful tests for future kernel work.

## Measurement and verification

AMD EPYC 9V74, Debian Clang 19.1.7, Blood 0.0.28, LAPACKE 3.12.1 and OpenBLAS pthread 0.3.29. One thread requested on logical CPU 3 of a shared Linux host. The [benchmark](measure.py) rotates executable order once per round, so each provider occupies each position once. Each entry is a median of six process medians for GEQRF or four for GEQP3, each with three warmups and 11 samples. The tie experiment uses six rounds. These data describe this machine and input family. For example, f64 GEQRF panel medians at 512 ranged from 16.28 to 22.45 ms.

The [harness](../../tests/shared/src/qr_timing.blood) uses the same dense square design in all timed providers, seed 2411. It excludes input restoration and the final reconstruction and orthogonality checks. At 512, QrPanel recorded one 4,104-byte Blood heap allocation and zero buffer copies in each routine and precision. The f64 native path recorded 2,228,240 bytes for GEQRF and 2,239,264 for GEQP3. Blood counters exclude foreign allocations. The JSON includes process peak memory, which includes setup.

- The [independent grids](../../docs/QR.md#verified-accuracy) passed 328 QR cases and 224 fits. Worst QrPanel relative reconstruction errors were 1.56 × 10⁻⁷ for f32 and 9.31 × 10⁻¹⁶ for f64. The [direct comparison](../../tests/shared/src/qr_compare.blood) matched QrRef in all 595,728 storage slots including guards. It also checked every fitted rank. Two larger padded rectangles added 24,326 slot comparisons.
- The [stress test](stress.blood) compared 2,056 GEQP3 matrices, covering eight families, both precisions, row counts just below, at and above the cutoff and two seeded 512 × 512 matrices. The four [NIST fits](../../docs/QR.md#independent-nist-data) passed with all three providers. QrPanel matched QrRef's reported coefficients and residuals.
- Linux passed 73 VM tests, 139 release tests, both heap guards and a separate reference LAPACK build. Chromium ran all 15 WebAssembly checks. Windows x64 and macOS arm64 produced respectively 36 and 35 grid objects plus 36 timing objects each. The Windows bridge link probe resolved 24 exports. Neither target ran natively here.

## Reproduce

Start with the [platform setup](../../docs/Platforms.md). From the repository root, use a logical CPU available on your host. The optional measurement and rounding scripts use the two checksum-verified BLAS snapshots. For offline use add `--release /path/to/release/pkg/blas --upstream /path/to/second/pkg/blas` to those scripts. The profile has [separate reproduction instructions](native.md).

```bash
python3 tools/verify.py --ci --bench --browser
python3 tools/nist.py /tmp/lapack-nist --qr-panel
python3 experiments/qr/rounding.py > /tmp/qr-rounding.json
taskset -c 3 python3 experiments/qr/ties.py > /tmp/qr-ties.json
work=$(mktemp -d)
taskset -c 3 python3 experiments/qr/measure.py --ir "$work/ir" > "$work/times.json"
cp -r workspace.blood lapack tests examples checks "$work/"
cp experiments/qr/stress.blood "$work/tests/shared/src/"
(cd "$work" && blood test contract -k 'QR screening stress' --engine native --release)
```

To inspect the f64 update using the same release flags, run the following Bash commands in the same shell. Replace `drows` with `srows` to inspect the f32 conversions.

```bash
for name in panel inner; do
  dir="$work/ir/$name"
  read -r -a flags <<< "$(sed -n 's/^cflags: //p' "$dir/MANIFEST.txt")"
  shard=$(grep -l '^define .*\.drows\$' "$dir"/*.ll | head -1)
  clang "${flags[@]}" -S "$shard" -o "$dir/update.s"
  sed -n '/^blood.*\.drows.*:/,/^\.Lfunc_end/p' "$dir/update.s" | grep -E 'vsub|vadd'
done
```
