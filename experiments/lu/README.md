# Single-thread LU in Blood

blood-lapack 0.10.0 · Blood 0.0.28 · Linux x86-64 · [Raw measurements and hashes](linux-x64.json)

How much of the gap to OpenBLAS can we close while keeping every pivot chosen by the scalar implementation on our test cases? At order 512 the [new provider](../../lapack/src/lu_panel.blood) reduced f64 GETRF from 41.35 ms to 7.56 ms. The [native provider](../../lapack/native/src/lu.blood) took 6.99 ms, including layout conversion. The experiment below explains why that last comparison depends on how the caller stores its data.

## Following the native call

Linux dynamic bindings led from `LAPACKE_dgetrf_work` to `dgetrf_` and then `dgetrf_single`. We read the [dispatcher](https://github.com/OpenMathLib/OpenBLAS/blob/8795fc7985635de1ecf674b87e2008a15097ffab/interface/lapack/getrf.c#L96-L115), [single-thread driver](https://github.com/OpenMathLib/OpenBLAS/blob/8795fc7985635de1ecf674b87e2008a15097ffab/lapack/getrf/getrf_single.c#L77-L177) and [small factorization](https://github.com/OpenMathLib/OpenBLAS/blob/8795fc7985635de1ecf674b87e2008a15097ffab/lapack/getf2/getf2_k.c#L94-L124) in OpenBLAS 0.3.29. Those three files match the corresponding files in [0.3.34](https://github.com/OpenMathLib/OpenBLAS/tree/e0166008be8e466242aa76b2ff75ce3f0fbf574a/lapack/getrf), the version used in Windows CI. Only Linux was profiled. We cannot infer the implementation of Apple Accelerate from these sources.

The driver recursively factors panels, applies pivots while packing data, solves an upper block with TRSM and uses a GEMM kernel for the trailing update. It also applies swaps to earlier columns. GETF2 selects a maximum-magnitude pivot. Its scaling guard on very small pivots is relevant to the [existing subnormal test](../../docs/LU.md#subnormal-pivots).

The [profiler](../scaling/profile.c) sampled during the column-major DGETRF bridge call. It checked that OpenBLAS reported one thread. Samples exclude Blood validation and conversion. These are counts from a 1 ms CPU timer. The remaining samples cover packing, other kernels and unresolved addresses.

| n | Calls | Samples | GEMM kernel | TRSM kernel | DLASWP_PLUS |
|---:|---:|---:|---:|---:|---:|
| 128 | 16,000 | 411 | 118 | 125 | 55 |
| 512 | 1,000 | 981 | 635 | 137 | 65 |
| 1,024 | 200 | 1,555 | 1,153 | 171 | 86 |

At 1,024, 74% of samples were in the GEMM kernel. That motivated work on the trailing update. OpenBLAS dispatched to its Cooperlake kernel family on this AMD host.

## What changed in Blood

1. Keep [LuRef's pivot search](../../lapack/src/lu_core.blood), direct division, whole-row swaps and input checks. Use the complete scalar path when the smaller dimension is at most 32.
2. Factor up to 32 columns. For each trailing strip, process rows from top to bottom. The first rows solve L₁₁ U₁₂ = A₁₂. Pack each completed upper row with a nonzero pivot. Store its original row index so later updates skip exactly zero pivots.
3. Use the same packed rows for A₂₂ ← A₂₂ − L₂₁ U₁₂. SIMD lanes work across independent columns. Each lane subtracts products in scalar order. A short strip reads and writes only live columns. Invalid lanes are zero-filled locally. The last wide panel still receives its upper solve.

This is a pure Blood implementation. The other [blocked experiment](../blocked/src/lu.blood) continues to test two pinned versions of Blood BLAS with separate TRSM and GEMM calls. Its 16-column panels and product accumulation order make it a useful independent comparison. The new layer uses no FFI and adds no package dependency or background workers.

## One pivot, two outcomes

Start with the 66 × 66 identity. Using one-based indices, set A₁,₆₅ = A₆₅,₁ = 1, A₂,₆₅ = A₆₅,₂ = h and A₆₆,₆₅ = h²/2. Take h = 2⁻¹³ in f32 or 2⁻²⁷ in f64. All inputs are exactly representable. The exact determinant is −h².

The first pivot is a tie. Keeping row 1, step 65 compares the magnitude of `(1 − 1) − h²` against h²/2. Row 65 wins. A grouped calculation of `1 − (1 + h²)` rounds the inner sum to 1. Now row 66 wins and the last pivot becomes zero. This explains how the observed outcomes can arise. The test does not identify every arithmetic instruction used by a vendor.

| Linux provider | Chosen row at step 65, both precisions | Final status |
|---|---:|---|
| LuRef, LuPanel | 65 | Success |
| LuBlocked with either pinned Blood BLAS | 66 | Singular at step 66 |
| LuLive with OpenBLAS 0.3.29 | 66 | Singular at step 66 |

This is a deliberately ill-conditioned example. Different rounding paths are legitimate. The [probe](../../tests/shared/src/lu_compare.blood) provides a regression test for the scalar-order contract. CI records the native choice separately in `lu-rounding.csv`. Neither the example nor a small reconstruction error establishes accuracy for arbitrary ill-conditioned solves.

## End-to-end time

Milliseconds on AMD EPYC 9V74, shared Linux host, logical CPU 3. Blood 0.0.28, Clang 19.1.7, LAPACKE 3.12.1, OpenBLAS pthread 0.3.29. One thread requested. Each cell is the median of seven process medians. Each process made three warmups and 11 measured calls. The order rotated so each GETRF implementation occupied each position once. The [timing harness](../../tests/shared/src/lu_timing.blood) excludes matrix construction, input restoration and the final residual check. GESV includes factorization and solving eight RHS columns.

| Routine | Type | n | LuRef | Loop | LuPanel | BLAS A | BLAS B | Native | Column | Ref / panel |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GETRF | f32 | 64 | 0.058 | 0.033 | 0.033 | 0.068 | 0.030 | 0.024 | 0.019 | 1.77× |
| GETRF | f64 | 64 | 0.059 | 0.036 | 0.034 | 0.072 | 0.034 | 0.027 | 0.021 | 1.72× |
| GETRF | f32 | 128 | 0.477 | 0.152 | 0.138 | 0.575 | 0.169 | 0.099 | 0.076 | 3.47× |
| GETRF | f64 | 128 | 0.496 | 0.165 | 0.164 | 0.672 | 0.188 | 0.130 | 0.096 | 3.02× |
| GETRF | f32 | 256 | 4.137 | 0.824 | 0.764 | 5.684 | 0.861 | 0.576 | 0.366 | 5.41× |
| GETRF | f64 | 256 | 4.692 | 1.613 | 1.444 | 6.919 | 1.800 | 0.982 | 0.727 | 3.25× |
| GETRF | f32 | 512 | 34.821 | 5.417 | 4.347 | 41.032 | 5.400 | 3.359 | 2.281 | 8.01× |
| GETRF | f64 | 512 | 41.347 | 8.885 | 7.559 | 52.895 | 11.412 | 6.988 | 4.372 | 5.47× |
| GESV | f32 | 512 | 38.051 | 5.815 | 5.394 | 48.870 | 8.974 | 3.719 | — | 7.05× |
| GESV | f64 | 512 | 41.963 | 10.215 | 8.994 | 54.278 | 11.409 | 8.068 | — | 4.67× |

- **Loop** keeps the LuPanel algorithm and replaces the explicit SIMD block with an ordinary 32-element loop. Both builds allow compiler vectorization.
- **BLAS A and B** use the previous blocked workspace with [release BLAS](https://github.com/anomalyco/blood/tree/c3b7430d145ebedb7248e0b92a86780d14c8c211/pkg/blas) and the [second pinned snapshot](https://github.com/anomalyco/blood/tree/83a3253396092ecf9540ce71c9060b8f1b73ec12/pkg/blas). Both use the same pinned compiler.
- **Native** includes the public row-major API. **Column** is a temporary square GETRF control. It supplies already-transposed storage and retains input, pivot and output checks. It rejects tiny pivots and transposes back outside the timer. Both produced identical reported reconstruction errors. Changing the layout removed about 37% of the native f64 median at 512, including the scratch allocation. This difference also includes cache effects and measurement noise.

At 512, LuPanel recorded zero Blood heap allocations and zero buffer copies inside the timer. The native GETRF path allocated 1,048,584 Blood bytes for f32 and 2,097,160 for f64. The packed row, tile and index arrays require 4,480 and 8,704 bytes respectively, independent of n. These are source-level storage sizes. Measured peak RSS includes the full process and setup. Blood heap counters exclude foreign allocations.

The apparent f64 gap to the public native call at 512 is small compared with the timing spread. Panel process medians ranged from 6.04 to 10.18 ms and native medians from 6.57 to 9.92 ms. An earlier five-round run had f32 panel and native medians of 6.25 and 3.42 ms. Both runs are in the JSON. Treat the ratios as observations for one machine and input family. The data support a large improvement over scalar Blood. Small differences between providers need retesting on dedicated hardware.

## What the compiler emitted

Clang compiled the Blood LLVM IR with the release manifest flags, including `-O3 -march=x86-64-v3 -ffp-contract=off`. We counted instructions from the scalar broadcast through the loop back edge in `sfactor_panels` and `dfactor_panels`.

| 32 columns per depth step | Packed multiplies | Packed subtracts | Vector stores to the stack inside the loop |
|---|---:|---:|---:|
| f32 ordinary loop | 4 | 4 | 4 |
| f32 explicit f32x8 | 4 | 4 | 0 |
| f64 ordinary loop | 8 | 8 | 8 |
| f64 explicit f64x4 | 8 | 8 | 0 |

In the ordinary f64 loop, a `vmovupd` to stack storage follows each `vsubpd`. In the explicit version the final row values stay in registers until the depth loop exits. The timings cannot attribute the entire difference to those stores. Other scheduling and bounds-check changes are possible. At 512, the ordinary loop already achieved a 4.65× improvement over scalar f64. Explicit SIMD added a further 1.18×. This gives the compiler team a small paired example for checking store elimination.

## Validation

The [grid](../../tests/shared/src/lu_grid.blood) checks 108 factorizations, 180 normal and 180 transpose solves and 180 combined solves. The new [comparison](../../tests/shared/src/lu_compare.blood) matched 1,795,096 factor slots, 24,704 pivot slots and 113,040 solution slots against LuRef, including guards. The grid includes small cases which take the scalar path. For GETRF, worst relative reconstruction errors were 2.67 × 10⁻⁷ in f32 and 4.46 × 10⁻¹⁶ in f64. [Five tests](../../checks/portable/src/lu_panel_tests.blood) cover the pivot example, validation, errors, tiny pivots, signed zeros, dense rectangular cases and short strips.

Linux passed 67 VM tests, 133 release tests and both heap guard modes. A separate build linked against reference LAPACK passed 133 release tests. Chromium ran the panel grid as WebAssembly. The grid and timing entry points compiled to 38 and 36 objects per target for Windows x64 and macOS arm64. The Windows bridge link probe resolved 24 exports. Runtime behavior on those two targets awaits CI.

## Reproduce

From the root, follow the [platform setup](../../docs/Platforms.md). Select a logical CPU available to your process. The two optional experiment scripts use [checksum-verified BLAS sources](../blocked/compare.py) in temporary workspaces. Supply `--release /path/to/release/pkg/blas --upstream /path/to/second/pkg/blas` to either script for an offline run. The normal CI command uses the repository alone with the installed tools and vendor library.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 tools/verify.py --ci --bench --browser
python3 experiments/lu/pivots.py > /tmp/lu-pivots.json
work=$(mktemp -d)
taskset -c 3 python3 experiments/lu/measure.py --rounds 7 --ir "$work" > /tmp/lu.json
for variant in loop panel; do
  dir="$work/$variant"
  read -r -a flags <<< "$(sed -n 's/^cflags: //p' "$dir/MANIFEST.txt")"
  shard=$(grep -l '^define .*dfactor_panels' "$dir"/*.ll | head -1)
  clang "${flags[@]}" -S "$shard" -o "$dir/shard.s"
  sed -n '/^blood.*\.dfactor_panels.*:/,/^\.Lfunc_end/p' "$dir/shard.s" | sed -n '/vbroadcastsd/,/jne/p'
done
```

For profiling, use the Linux x86-64 pthread build of OpenBLAS. The shared profiler retains the original Cholesky mode when the `lu` argument is omitted. Historical Cholesky hashes correspond to [the 0.9.0 source](https://github.com/nsram/blood-lapack/blob/b2a918e9d62b9c458ab772eadefde8b586c23852/experiments/scaling/profile.c).

```bash
clang -O3 -std=c11 experiments/scaling/profile.c lapack/native/bridge.c \
  -llapacke -Wl,--no-as-needed -l:liblapack.so.3 -lopenblas -lm -ldl -o /tmp/lu-profile
LD_DEBUG=bindings /tmp/lu-profile 512 100 lu 2>&1 | grep -i getrf
taskset -c 3 /tmp/lu-profile 128 16000 lu | sort | uniq -c | sort -nr
taskset -c 3 /tmp/lu-profile 512 1000 lu | sort | uniq -c | sort -nr
taskset -c 3 /tmp/lu-profile 1024 200 lu | sort | uniq -c | sort -nr
```
