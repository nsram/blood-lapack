# blood-lapack 0.1.0 validation

**30 December 2026 · Linux x86-64 and Chromium**

> These are the original measurements before the GitHub Actions packaging update. The current benchmark runs both precisions and starts a separate process for every order and provider. Current memory and timing results should be compared within the same workflow run. See the [CI guide](../README.md#github-actions).

Both implementations passed the Cholesky contract on Linux. Across 744 generated cases per configuration the largest error relative to its acceptance threshold was 1.34% or less. Strongly correlated and near-singular cases were checked separately. macOS and Windows still require native builds and numerical runs before claiming support.

## Tests actually executed

| Check | Linux with OpenBLAS | Linux with reference LAPACK |
|---|---:|---:|
| Type and ownership checks | Pass | Pass |
| Lint findings | 0 | 0 |
| Release tests | 23/23 | 23/23 |
| Release with `--guard` | 23/23 | 23/23 |
| Release with `--guard=underflow` | 23/23 | 23/23 |
| UndefinedBehaviorSanitizer | 23/23 | 23/23 |
| AddressSanitizer with leak detection off | 23/23 | 23/23 |
| Portable contracts in Blood VM | 8/8 | 8/8 |

The same 23 tests ran in each native configuration. Four check layout helpers and the pure factor, two verify native status mapping, eight shared contracts run once per provider, and one directly compares the providers. The comparison checks factors at orders 1, 7, 32, 65 and 129 with both triangle choices and precisions. Absolute differences must be at most `5e-14 * (1 + abs(ref))` for f64 or `3e-6 * (1 + abs(ref))` for f32. Unused entries must retain their original values.

**Sanitizer limitation.** The initial default AddressSanitizer runs ended in a LeakSanitizer fatal error in all 23 test processes per configuration. The environment prevented its thread inspection. Supplying environment variables to the test driver did not resolve this consistently. A test-only link object defining `const char *__asan_default_options(void) { return "detect_leaks=0"; }` allowed the address checks to finish. This hook is absent from the package and normal builds. Leak checking remains unverified. Vendor shared libraries were prebuilt, outside the sanitizer build.

## Numerical evidence

| Configuration | Passed | Worst relative f32 error | Worst relative f64 error |
|---|---:|---:|---:|
| Pure Blood, native Linux | 744/744 | 7.7871e−8 | 7.8682e−16 |
| LAPACKE with OpenBLAS | 744/744 | 9.1632e−8 | 2.2825e−16 |
| LAPACKE with reference LAPACK | 744/744 | 4.1278e−7 | 7.8694e−16 |
| Pure Blood, Chromium Wasm | 744/744 | 7.7871e−8 | 7.8682e−16 |

These are the same inputs in each row. The [sweep](../tests/shared/src/sweep.blood) uses 31 orders between 1 and 257, seeds 1, 7661 and 62026, strides n and n+3, upper and lower storage, and two precisions. This gives 93 distinct mathematical matrices and 744 factorization calls. The off-diagonal entries are multiples of 1/256 in [−0.5, 0.5]. The diagonal 1 + n/2 guarantees strict diagonal dominance. The input values are exactly representable in both precisions.

The [independent reconstruction loop](../tests/shared/src/reconstruct.blood) evaluates the relative Frobenius residual `||A − LLᵀ||F / ||A||F` in f64, transposing upper output logically. It checks positive diagonals and rejects nonfinite residuals. Each case must meet `50 * n * epsilon`, using epsilon 2⁻²³ or 2⁻⁵². Guard values use distinct NaN bit patterns in the opposite triangle and padding. Reconstruction tests the defining equation without requiring the two implementations to round identically.

### Separate stress and failure cases

- Exact 2×2 examples use a minimal final row and a padded stride. An additional exact 3×3 factor checks the pure implementation.
- A 65×65 covariance matrix uses `A(i,j) = 1 + min(i,j) h²` with zero-based indices and h = 2⁻¹¹ for f32 or 2⁻²⁴ for f64. The first column of the lower factor is one and all later lower-triangular entries equal h. Both implementations reproduced every selected entry exactly. This tests cancellation against a known answer.
- A rank-one 2×2 matrix made positive definite by increasing the last diagonal one representable step yielded the expected small final pivot. Diagonal matrices spanning very different normal exponents produced the expected powers of two.
- Zero-order, invalid stride, insufficient span, checked overflow, LP64 limits, selected NaNs and infinities exercise validation. Indefinite and singular examples exercise failing minors 1, 2 and 67. Native status tests also simulate negative and out-of-range codes.

This is a bounded test corpus. In particular, the generated matrices are generally well-conditioned. The results give no universal guarantee of agreement at the positive-definite boundary or on arbitrary extreme exponents.

## Timings

Lower-triangular DPOTRF in release mode, single thread requested, milliseconds per full public call. The last column is peak resident memory in KiB for the entire benchmark process across all sizes.

| Run and provider | n = 64 | n = 256 | n = 512 | Peak KiB |
|---|---:|---:|---:|---:|
| A · Pure Blood | 0.02954 | 3.66141 | 21.26113 | 4,916 |
| A · OpenBLAS | 0.01328 | 0.34880 | 2.20882 | 9,204 |
| B · Pure Blood | 0.02948 | 2.93287 | 33.48758 | 4,872 |
| B · Reference LAPACK | 0.02610 | 2.05856 | 21.12663 | 6,072 |

Each size uses three warmups, then the median of 11 measured calls. [The Blood timer](../tests/shared/src/timing.blood) includes shape and finiteness validation and excludes input generation, cloning and reconstruction. It checks the last diagonal each time and reconstructs the final factor. All timed calls recorded zero Blood heap allocations and zero Blood buffer copies. These counters cannot observe vendor allocations. GNU time measured peak RSS, which includes the loader, runtime, input and copy.

Run A gave a 9.63× ratio at order 512. The two pure Blood medians at this order differed substantially on the shared host. Treat this as evidence for the utility of an accelerated path and avoid extrapolating a fixed speedup to other machines. The native peak included additional shared libraries.

## Platforms and version pins

- Debian 13.7 x86-64, Linux 6.18.64, AMD EPYC 9V74, Clang 19.1.7, Python 3.12.16. The runner requests one thread via `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS`. It disables Blood's verdict cache. No CPU pinning.
- [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28), tag commit `c3b7430d145ebedb7248e0b92a86780d14c8c211`, compiler `#de7e0ab5` and store `#b6a0044a`. The BLAS architecture was reviewed at commit `7d1a78ee168ae5abf08772b22d0c817fffd873ee`.
- LAPACKE 3.12.1-6 in both configurations. Run A resolved `libblas.so.3` and `liblapack.so.3` via OpenBLAS pthread 0.3.29+ds-3. Run B resolved the Debian reference BLAS and LAPACK 3.12.1 libraries. Dynamic library names were recorded. The pure executable had no numerical library dependency.
- Chromium headless 156.0.8078.79, Playwright 1.62.0, `wasm32-wasip1`. The standalone portable contract printed `PASS portable contract`. The sweep had the same maximum errors as native Blood. Without the native compiler wrapper, the two Wasm executables were 25,681 and 58,541 bytes respectively. The wrapper build had larger artifacts. These sizes describe test executables.
- For macOS arm64 and Windows x64, both sweep entry points emitted LLVM IR. Clang compiled all 32 shards per entry and target to Mach-O arm64 or Windows COFF objects. Windows also passed a separate C bridge DLL link against OpenBLAS 0.3.34 x64 with MinGW-w64 12.0.0-5 headers and the MSVC target. DLL ordinals 7853 and 7237 matched the double and single `_work` exports. Neither full application was linked or run on those operating systems. Apple SDK compilation is outstanding.

## Reproducing and inspecting results

Use the [platform instructions](Platforms.md) to select the provider. With GNU time, Playwright and Chromium installed, run the following from the workspace root.

```bash
python3 tools/verify.py --guards --browser --bench --gnu-time /usr/bin/time > run.json
blood test --engine native --release --ubsan
blood test --engine native --release --asan
```

On a normal host leave leak checking enabled. Rebuild after changing the selected libraries and verify them with `ldd`. Compare residuals and error counts first. The measured times are observations, never acceptance thresholds.

[Run A JSON](../evidence/linux-openblas.json) · [Run B JSON](../evidence/linux-reference.json) · [Isolated portable JSON](../evidence/portable.json) · [Sanitizer summaries](../evidence/sanitizers.json) · [Archive checksums](../evidence/upstream-sha256.txt)
