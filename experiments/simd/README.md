# Can a checked Blood loop stay vectorized?

**0.14.0 · Linux x86-64 · single-threaded.** Yes, but the way the code expresses addresses matters. In the symmetric eigensolver, a named index restored SIMD execution. Giving the compiler the two complete row bounds enabled a faster ordinary loop. In the SVD, explicit SIMD was already running. The gain came from using checked column views.

- [Standalone compiler issue and minimal Blood source](repro/issue.md) · [54 counter results](repro/counts.json)
- [SVD bounds and overflow controls](svd/README.md) · [SYMV and SYR2 measurements](symmetric/README.md)
- [Release timings, QL controls, counters and test results](linux-x64.json) · [Maintainer notes](../../docs/Blood.md#why-a-generated-vector-loop-never-ran)

## Public calls

[Compare](compare.py) builds the [0.13.0 tree](https://github.com/nsram/blood-lapack/commit/e9828b1f8c63f78453cad4ea085d039899bc9f81), this release and the unchanged native provider. SVD returns both thin vector matrices. QL returns all eigenvectors and signed values. Native uses GESDD and SYEVD respectively. All costs include validation, packing, scratch allocation and output. Data generation and numerical checks are outside the timer.

| Job | Type | n | 0.13.0 ms | 0.14.0 ms | Native ms | Old / new | New / native |
|---|---|---:|---:|---:|---:|---:|---:|
| SVD | f32 | 128 | 12.435 | 10.290 | 1.684 | 1.21× | 6.11× |
| SVD | f64 | 64 | 1.635 | 1.399 | 0.530 | 1.17× | 2.64× |
| SVD | f64 | 128 | 14.293 | 11.536 | 2.625 | 1.24× | 4.39× |
| SVD | f64 | 256 | 101.553 | 76.736 | 14.335 | 1.32× | 5.35× |
| QL | f32 | 128 | 1.502 | 1.260 | 0.839 | 1.19× | 1.50× |
| QL | f64 | 64 | 0.230 | 0.203 | 0.286 | 1.13× | 0.71× |
| QL | f64 | 128 | 1.649 | 1.329 | 1.406 | 1.24× | 0.94× |
| QL | f64 | 256 | 13.301 | 10.703 | 7.090 | 1.24× | 1.51× |

The release comparison ran after the validation jobs, on CPU 3 of a shared AMD EPYC 9V74 with Blood 0.0.28, Clang 19.1.7, LP64 LAPACKE 3.12.1 and OpenBLAS 0.3.29 pthread. One thread requested. The table uses the median of six process medians, one per permutation of the three providers. Each process warmed up three times and measured eleven calls. We timed the same deterministic input at each size across the three builds.

The f64 QL medians at 128 ranged from 1.255 to 1.450 ms for Blood and 1.295 to 2.774 ms for native. The ranges overlap. At 256, native had a clearer advantage. SVD has a larger remaining gap at both sizes. Native uses a different algorithm for each problem, and the f32 Blood solvers work internally in f64.

All before/after pairs had identical error metrics and Blood heap counters. At 128 in f64, SVD allocated 263,192 bytes in three allocations and QL allocated 264,224 bytes in four. Both recorded zero buffer copies. These are per-call Blood counters. External allocations are excluded.

## Which QL loop ran?

The [ablation script](ql.py) changes the source in temporary directories. [Execution counters](lanes.py) run in separate instrumented builds. They count iterations of the ordinary scalar loop, a packed loop updating four pairs or an unrolled packed loop updating eight pairs with two four-lane instructions. Counts below cover all 14 calls at 128. Timings are milliseconds per full f64 vector solve. Eight rounds rotated the starting program. This study overlapped some other verification jobs. Use the separate table above for release comparisons.

| Rotation variant | 127 ms | 128 ms | 256 ms | Scalar at 128 | Four pairs | Eight pairs |
|---|---:|---:|---:|---:|---:|---:|
| 0.13.0 explicit SIMD | 2.379 | 2.272 | 16.128 | 0 | 8,348,032 | 0 |
| Ordinary loop, repeated index | 5.012 | 5.064 | 32.702 | 33,392,128 | 0 | 0 |
| Ordinary loop, named second index | 1.838 | 1.956 | 12.311 | 1,043,504 | 8,087,156 | 0 |
| Ordinary loop, explicit extent assertion | 1.841 | 1.588 | 12.413 | 0 | 0 | 4,174,016 |
| Old rotation plus shared SYMV and SYR2 | 2.361 | 2.137 | 15.120 | 0 | 8,348,032 | 0 |
| New ROT with shared span helper | 4.546 | 3.864 | 30.471 | 33,392,128 | 0 | 0 |
| New ROT with local validation | 1.863 | 1.653 | 12.175 | 0 | 0 | 4,174,016 |
| Native SYEVD | 1.454 | 1.425 | 6.664 | — | — | — |

The three ordinary-loop controls with the old reduction start from the same 0.13.0 QL source as the explicit SIMD baseline. The simple change from `qt[y+i]` repeated twice to `let k = y+i` followed by `qt[k]` on both accesses recovered most of the lost performance. The extent assertion is a separate alternative to naming the index. At 127, the shipped loop processed 120 pairs per rotation in fifteen packed iterations and the remaining seven pairs individually. All seven Blood versions performed the same number of rotations and produced identical grid observations.

The two new ROT builds use the same arithmetic and layout contract. The helper version delegates validation to `span(2,n,ld,a.len())?`. The local version keeps the stride, footprint and length checks in the row function. Despite a named index in both versions, only the latter executed its packed loop on these three inputs. This second result is sensitive to inlining and loop analysis. We have isolated the repeated-index mechanism separately in the [small example](repro/issue.md). It would take further evidence to attribute both effects to one compiler transformation.

Values alone skip basis rotations. At 128, previous and current f64 values-only times were 0.607 and 0.631 ms, while f32 gave 0.626 and 0.607 ms. There is no consistent speedup in that job.

## Reusable kernels

The local `lapack.kernels` namespace follows the package's row-major, checked LP64 layout conventions. The service API and compiler pin are unchanged. [ROT](../../lapack/src/rot.blood) computes both outputs from the original pair, with the BLAS sign convention. `x′ = cx + sy` and `y′ = cy − sx`. The QL chase passes the negative sine. Jacobi retains its factored expression to preserve cancellation and its update order.

| Calls | Layout and role |
|---|---|
| `srot`, `drot` | Two separate mutable vectors with positive increments |
| `srot_rows`, `drot_rows` | Two disjoint rows in a single mutable buffer. Require `ld ≥ n` and at least `ld + n` elements for nonempty rows. QL calls `drot_rows`. |
| `ssymv`, `dsymv` | Selected-triangle symmetric matrix-vector product for the Householder reduction |
| `ssyr2`, `dsyr2` | Symmetric rank-two update confined to the selected triangle |

[Rotation tests](../../lapack/src/rot_tests.blood) exercise strided and padded storage, exact minimum extents, tails, overlap rejection, overflow and unchanged destinations on invalid input. The [symmetric tests](../../lapack/src/symmetric_tests.blood) check inactive triangles and suppressed reads. These are the subset needed here. They do not implement negative increments or all BLAS conventions.

## Validation

- Linux passed check, lint, 88 portable VM tests, all 160 native release tests, both guard reruns and a second release run linked against reference LAPACK. The manual blocked comparison passed with one timing round, including 13 kernel VM tests. All 35 CSV row counts matched 0.13.0.
- QL matched 0.13.0 on 1,104,000 output slots including guards over 1,152 inputs. SVD matched all 320 base and 1,125 scaled grid observations, and the separate SIMD comparison covered 545,616 slots. The 100-digit reports for both algorithms were byte-identical to the prior reports. These changes preserve earlier limitations near numerical zero.
- All 18 WebAssembly modules ran in Chromium. The two affected grid and timing programs cross-compiled to objects for Windows x64 and macOS arm64. The Windows bridge probe linked all 24 exports. Neither cross-build establishes native runtime behavior.

## Reproduce

Use the [Linux setup](../../docs/Platforms.md) and choose an available logical CPU. Run the following from the root with Git history available. The assembly instrumentation expects the specific Clang 19 patterns from this build. The diagnostic does not affect the timed code or the library.

```bash
set -eu
work=$(mktemp -d)
mkdir "$work/previous"
git archive e9828b1f8c63f78453cad4ea085d039899bc9f81 | tar -x -C "$work/previous"
python3 tools/verify.py --ci --bench --browser
blood test -k 'lapack.kernels.' --engine vm
python3 tools/eigen_reference.py --fast > "$work/eigen.json"
python3 tools/svd_reference.py --fast > "$work/svd.json"
taskset -c 3 python3 experiments/simd/compare.py "$work/previous" > "$work/releases.json"
taskset -c 3 python3 experiments/simd/ql.py "$work/previous" --ir "$work/ir" > "$work/ql.json"
python3 experiments/simd/lanes.py "$work/ir" > "$work/lanes.json"
python3 experiments/simd/repro/check.py --sources-only
```

The two reference commands require mpmath. For a later Blood release, start with the [standalone Markdown](repro/issue.md) in an empty directory. The counter script also accepts `--blood /path/to/blood --clang clang-19 clang-21 clang-23`. The optional IR control is specific to the measured lowering. Start with `--sources-only` when the IR changes. See also the [SVD controls](svd/README.md#reproduce) and [symmetric kernel controls](symmetric/README.md#validation-and-reproduction).
