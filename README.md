# blood-lapack

**Cholesky factorization and linear solves for Blood 0.0.28** · Package version 0.2.0

Compute an in-place lower or upper Cholesky factor with `spotrf` (f32) or `dpotrf` (f64). Reuse it to solve A X = B with `spotrs` or `dpotrs`, for one or more right-hand sides. Choose a pure Blood implementation or the host's numerical library at the application boundary. Both accept the same row-major slices and padded row strides. The design follows [Blood's BLAS providers](https://github.com/anomalyco/blood/tree/c3b7430d145ebedb7248e0b92a86780d14c8c211/pkg/blas).

## GitHub Actions

The [CI workflow](.github/workflows/ci.yml) runs on pushes and pull requests. To run it manually, select **Actions → Blood LAPACK CI → Run workflow**. The separate [Cholesky experiment](.github/workflows/experiment.yml) runs only on manual dispatch. Run it once the workflow is on the default branch. It compares the scalar provider, blocked Cholesky with two versions of Blood BLAS, and native LAPACK on the same three platforms. See [results and reproduction](experiments/blocked/README.md).

| Runner | Architecture | Native library |
|---|---|---|
| `ubuntu-24.04` | x86-64 | LAPACKE and OpenBLAS pthread |
| `windows-2025` | x64 | OpenBLAS 0.3.34 with LAPACKE, MSVC and LLVM |
| `macos-15` | Apple Silicon ARM64 | Apple Accelerate |

Each job installs the checksum-pinned Blood 0.0.28 release, checks architecture and linkage, and runs both providers. The jobs run independently. A failure on one runner leaves the others running. No repository secrets are required.

Each job checks the following.

- Type and ownership checks, lint, 10 portable VM tests, 33 native release tests and two examples. Linux also repeats the native suite with both heap guard modes.
- 744 factorizations per provider across 31 orders, three seeds, two strides, both triangles and both precisions. CI checks the complete case grid and compares each relative Frobenius residual against `50 × n × machine epsilon`.
- 336 solve checks per provider across 14 sizes, both precisions and triangles, two strides and 1, 3 or 8 right-hand sides. Check the known solution, reconstruct B and verify read-only factors and untouched padding.
- Lower SPOTRF and DPOTRF timings at orders 64, 256 and 512. Each provider, size and precision runs in a fresh process with three warmups and 11 samples. One numerical library thread is requested. Performance is reported without a fixed speed threshold.

### Reading the results

Open the workflow summary for pass counts, worst and median reconstruction errors, percentage of tolerance consumed, timing ratios, peak memory and allocation counters. Download each platform's artifact for the detailed measurements. Successful jobs retain these files for 30 days.

| File | Contents |
|---|---|
| `summary.md` | Human-readable job summary |
| `results.json` | Commit, runner, CPU, compiler, provider, linked libraries, suite counts, elapsed times, executable sizes, individual residuals and raw timings |
| `accuracy.csv` | 1,488 residuals with order, seed, stride, triangle, precision and tolerance |
| `solves.csv` | 672 solution and residual checks with order, precision, triangle, RHS count, padding and tolerance |
| `timings.csv` | 12 benchmark configurations with mean, median, standard deviation, quartiles, range, approximate GFLOP/s, speedup, reconstruction error, peak RSS, Blood allocation counts, bytes and copies |
| `samples.csv` | All 132 timed calls in nanoseconds |
| `commands.log` | Command output, exit status and elapsed time for verification steps |

Speedup is the ratio of pure Blood to native median time on the same runner. Peak RSS includes the process, matrix setup and loaded libraries up to the final measured call. The counters cover Blood allocations only. Compare the raw samples before attributing a difference to the implementation. Hosted runners can vary across runs. An unavailable memory reading appears as `n/a`.

### Validation status

Version 0.2.0 was exercised on Linux x86-64 with LAPACKE and OpenBLAS. Both blocked configurations also ran in Chromium via WebAssembly. Windows x64 and Apple Silicon need new native runs for 0.2.0. The archived [validation notes](docs/Validation.md) and [measurements](evidence/) cover 0.1.0. The [experimental notes](experiments/blocked/README.md) cover 0.2.0.

[Platform setup](docs/Platforms.md) · [Reference implementation](lapack/src/ref.blood) · [Native bridge](lapack/native/bridge.c)


## Quick start

Use [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) and a compatible Clang toolchain. Run from the directory containing `workspace.blood`.

```bash
blood run examples_portable.main --release
blood test checks_portable --engine vm
blood test checks_portable --engine native --release
blood run checks_portable.sweep.main --release
blood run checks_portable.solve.main --release
```

The example prints `L = [[2.0, 0], [1.0, 3.0]]`. The sweep prints JSON for 744 factorization checks. The solve program prints 336 observations. On a machine with the [native dependencies](docs/Platforms.md) installed, run both providers together.

```bash
blood run examples_accelerated.main --release
blood test --engine native --release
blood run checks_accelerated.sweep.main --release
blood run checks_accelerated.solve.main --release
```

The optional runner builds the examples, checks test counts, verifies the sweeps and writes a JSON report to standard output. It uses Python 3 for orchestration. All matrix generation, factorization, reconstruction and timing loops run in Blood or the selected native LAPACK provider.

```bash
python3 tools/verify.py --portable-only
python3 tools/verify.py --guards --bench
```

Add `--browser` for the portable WebAssembly checks. Add `--gnu-time /usr/bin/time` with `--bench` on Linux to collect a second peak RSS measurement from GNU time. To reproduce the Actions checks on a suitably configured host, run `python3 tools/verify.py --ci`. It writes to `ci-results/`. Test executables live in a temporary directory.

## Factor once and solve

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

### Solve contract

`spotrs` and `dpotrs` accept `(triangle, n, nrhs, factor, lda, mut b, ldb)`. Supply a Cholesky factor in the selected triangle. Each column of the row-major n × nrhs matrix B is a right-hand side. For nonempty B, `ldb >= nrhs`, the minimum span is `(n−1)*ldb + nrhs` and `n*ldb` must fit a signed 32-bit integer. Both empty orders and zero RHS counts return immediately.

The factor is read-only. A nonpositive diagonal yields `InvalidFactor` with a one-based index. `NonFiniteRhs` uses zero-based coordinates. Layout and input checks precede writes. A numerical failure can leave B partially updated. The pure implementation uses two triangular solves. Native LAPACK receives a transposed view of the factor and a packed column-major RHS when necessary. A contiguous single RHS needs no packing.

**Upgrade note.** Clients using the supplied layers keep the same POTRF calls. Custom implementations of `lapack.Lapack` must also implement both POTRS methods. Exhaustive matches on `lapack.Error` need the two new cases.

## Storage and errors

- The matrix uses row-major storage with element offset `i*ld + j`. Pass a mutable slice of `f32` or `f64`, the matrix order `n` and the leading dimension `ld` in elements. The caller chooses `.Lower` for A = LLᵀ or `.Upper` for A = UᵀU. The selected triangle is the sole input and is replaced by its factor. The opposite triangle and any padding remain untouched. Symmetry is implicit.
- Zero order is a successful no-op. For nonzero order require `ld >= n` and at least `(n−1)*ld + n` entries. `lapack.required_len` computes that span with checked arithmetic. Both providers also enforce `n*ld <= 2,147,483,647` to bound rectangular indexing in LP64 implementations. This deliberately conservative cap is separate from the span calculation.
- Layout errors are `InvalidLeadingDim`, `BufferTooSmall` and `DimensionOverflow`. The complete selected triangle is checked for finite values before any write. `NonFinite` reports a zero-based row and column. These validation errors leave the input unchanged.
- `NotPositiveDefinite` reports the first failing leading minor, starting at one. `ArithmeticFailure` covers nonfinite arithmetic detected by the pure provider. The native provider interprets LAPACK's `INFO` and reports unexpected codes as `Backend`. Discard the selected triangle after a numerical or backend failure. Keep an input copy if the original is needed.
- The reference f32 routines accumulate products in f64 and round each stored entry to f32. Native kernels can round differently, especially near singularity. Success alone does not establish good conditioning.

## Package map and scope

| Location | Responsibility |
|---|---|
| `lapack/src` | Service, types, validation, pure implementation and internal TRSM/SYRK kernels |
| `lapack/native` | Optional provider, restricted foreign symbols, platform links and C adapter |
| `tests/shared` | Provider-independent examples, failure cases, reconstruction, sweep and timing |
| `checks` | Provider wiring, cross-provider comparison and runnable test entry points |
| `examples` | Minimal clients showing both dependency declarations |
| `tools` | Optional test orchestration and in-browser execution |
| `experiments/blocked` | Opt-in blocked POTRF, benchmark script and Linux measurements |

The current scope is real symmetric positive definite systems. LU factorization and solves are the next proposed milestone. QR and SVD are outside the current release. For least squares, forming normal equations and then applying Cholesky can square the condition number.

This source archive includes no vendor binaries, SDK headers or upstream datasets. No distribution license has been selected for the new code.
