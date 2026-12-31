# SVD · checked column views

The [0.12.0 study](../../svd/README.md#inspect-the-generated-loop) counted nine guard branches inside the fused four-lane loop. In 0.14.0 both that loop and its companion right-vector rotation had **zero inner guard branches** on the same compiler and target. The compiler still checks the views. All four-lane loads and stores use the [same arithmetic](../../../lapack/src/svd_fast.blood) and retain the scalar tail.

```blood
// Column x starts at offset x and has h elements. i advances by four.
// 0.13.0 used std.simd.f64x4.load_slice(b,x+i)
let l = std.simd.f64x4.load_slice(b[x..x+h],i) // 0.14.0
```

Holding three named views across the stores triggered a `live_view` error in Blood 0.0.28. Here each view lasts for a single load or store. The fused loop reads both columns and the lookahead before writing either output. The lookahead can refer to the first column on the last rotation. This transformation needs no assumption that all three spans are disjoint.

## Controls

[Raw measurements](linux-x64.json) · AMD EPYC 9V74 · Linux x86-64 · Blood 0.0.28 · Clang 19.1.7 · CPU 5 on a shared host. The [script](controls.py) changes only the two rotation loops in throwaway workspaces. Our measurements used the [0.13.0 source](https://github.com/nsram/blood-lapack/commit/e9828b1f8c63f78453cad4ea085d039899bc9f81) with this release’s SVD change. Rerunning uses the local workspace. It runs the same [full SVD benchmark](../../../tests/shared/src/svd_timing.blood) in each build. The first five builds use the compiler's normal release options. The last two repeat the comparison with `-fno-unroll-loops` on the LLVM shard containing the Jacobi sweep.

The `fused` build changes only the rotation with three reductions. The `right` build changes only the right singular vectors. The `views` build combines them.

Table entries are median milliseconds over seven round medians. Each process has three warmups and 11 timed calls. The starting build rotates each round. Guard columns count branches to bounds and overflow traps respectively in the main packed body. Width counts element pairs per loop iteration, including compiler unrolling.

| Build | Fused guards | Right guards | Widths | f64 at 64 | f64 at 128 |
|---|---:|---:|---:|---:|---:|
| offsets | 6 + 3 | 4 + 2 | 4 / 4 | 1.969 | 15.345 |
| preflight | 6 + 0 | 4 + 0 | 4 / 4 | 2.103 | 12.561 |
| fused | 0 + 0 | 4 + 2 | 8 / 4 | 1.671 | 12.009 |
| right | 6 + 3 | 0 + 0 | 4 / 8 | 1.784 | 12.143 |
| views | 0 + 0 | 0 + 0 | 8 / 8 | 1.524 | 10.177 |
| offsets no unroll | 6 + 3 | 4 + 2 | 4 / 4 | 1.956 | 14.825 |
| views no unroll | 0 + 0 | 0 + 0 | 4 / 4 | 1.551 | 10.094 |

Both views together gave a 1.51× speedup at f64 order 128. With unrolling disabled in the Jacobi shard the ratio was 1.47×. Two additional comparisons rotated just the offsets and views builds. At f32 order 128, six rounds gave 13.061 versus 10.676 ms. At f64 order 256, four rounds gave 120.432 versus 83.920 ms. Both precisions compute in f64. The timings come from a shared host and include periods of concurrent verification.

The explicit preflight adds checked assertions before each rotation. It removed the overflow branches in the hot loops while leaving the bounds branches. The views also changed pointer arithmetic, register allocation and unrolling. The no-unroll builds help separate the effects, but the option applies to other functions in the same shard too. None of the timings assigns a cost to any single branch.

The five source versions gave identical JSON for 320 base and 1,125 scale tests. Each matched SIMD Jacobi on 545,616 storage slots across 184 further inputs. All timed versions had identical error metrics, heap allocations, heap bytes and buffer copy counts within each case. The separate [stress test](../../svd/stress.blood) passed 2,048 comparisons on the checked views.

## Reproduce

From the repo root use the [Linux toolchain](../../../docs/Platforms.md) and a free logical CPU. Set Clang 19 on PATH. Run `taskset -c 5 python3 experiments/simd/svd/controls.py > /tmp/svd-views.json`. The static counter expects this compiler's inlining and instruction patterns and may need review on another target. For the historical 0.12.0 controls and source hashes use that release's checkout. The checked-in controls still support the lookahead ablation on the current code.
