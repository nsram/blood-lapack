# Building blood-lapack

Use the [Blood v0.0.28 release](https://github.com/anomalyco/blood/releases/tag/v0.0.28). The [target list](https://github.com/anomalyco/blood/blob/c3b7430d145ebedb7248e0b92a86780d14c8c211/docs/targets.md) and [FFI guide](https://github.com/anomalyco/blood/blob/c3b7430d145ebedb7248e0b92a86780d14c8c211/docs/guide/ffi.md) describe the toolchain. Commands below assume the root of the extracted workspace. The portable examples and unit tests need only Blood and its build tools. Python is optional.

The [0.14.0 CI run](https://github.com/nsram/blood-lapack/actions/runs/53057264937) passed on all three native targets below. Version 0.15.0 keeps that compiler pin and solver code. Its [published benchmark table](../README.md#optimized-blood-vs-native-lapack) comes from a separate local Linux run.

## Portable

Use the `lapack` package alone for a pure Blood client. From this workspace, `blood test checks_portable --engine native --release` selects only portable contracts. A full workspace test also builds the optional FFI package. `python3 tools/verify.py --portable-only` runs the portable suite, example and numerical sweep and reports the dynamic numerical libraries on Linux.

## Linux x86-64

For Debian 13, use the standard integer API in [LAPACKE](https://packages.debian.org/trixie/liblapacke-dev) and OpenBLAS. A system installation in the default compiler search paths can use the following commands.

```bash
sudo apt install clang liblapacke-dev libopenblas-dev
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
blood build checks_accelerated.sweep.main --release -o ./lapack-sweep
ldd ./lapack-sweep | grep -E 'blas|lapack'
./lapack-sweep
blood test --engine native --release
```

Linux links `liblapacke`. The loader and BLAS/LAPACK providers determine which numerical kernel executes. Check resolved paths, especially on machines with multiple providers. The evidence used extracted Debian packages in local directories and a compiler wrapper supplying the include, library and runtime paths. One wrapper selected OpenBLAS. A second wrapper omitted the OpenBLAS directories so the host reference libraries loaded. Both configurations used the same LAPACKE headers and shared library. No system alternatives were changed.

## macOS arm64

Use macOS 15 or later with Xcode Command Line Tools, the Apple SDK and the corresponding Blood release. The package selects the [Accelerate framework](https://developer.apple.com/documentation/accelerate/blas-library) and defines `ACCELERATE_NEW_LAPACK` before including its headers. It uses the SDK's `__LAPACK_int`, `spotrf_`, `dpotrf_`, `spotrs_`, `dpotrs_` and the single- and double-precision GETRF, GETRS, GESV, GEQRF, GEQP3, ORGQR, ORMQR, GESDD and SYEVD declarations. Keep the ILP64 option off.

```bash
export VECLIB_MAXIMUM_THREADS=1
blood test --engine native --release
blood run checks_accelerated.sweep.main --release
python3 tools/verify.py --bench > macos-arm64.json
```

For a fresh run, verify the SDK build and link, then check for 160 passing tests plus 744 Cholesky factorizations, 336 Cholesky solves, 648 LU observations, 328 QR cases and 224 least-squares checks per provider. Also expect 1,445 SVD observations for each of the three Blood providers and native LAPACK. The [SVD study](../experiments/svd/README.md) also compares 545,616 output slots between the two SIMD implementations. Each of the five symmetric eigenvalue grids has 1,152 inputs and 2,304 calls. The [eigenvalue study](../experiments/eigen/README.md) also compares 442,552 slots for tiled and SIMD Jacobi. The SVD solve grids add 896 fits and 336 pseudoinverses across the providers. The two refinement grids add 1,344 systems. The standard CI command checks 148 reported backward errors against exact rational calculations. The [SIMD study](../experiments/simd/README.md) adds six kernel tests. The manual BLAS workflow runs all 13 kernel tests in the VM. The [single-thread panel checks](../experiments/scaling/README.md) repeat both Cholesky grids, including bitwise comparisons with Ref. [Panel LU](../experiments/lu/README.md) repeats all 648 LU checks with bit comparisons against LuRef. The rounding probe reports the backend decision on a separate ill-conditioned input. The [QR comparison](../experiments/qr/README.md) also checks both full grids against QrRef and records factorization timings. The Linux cross-build checks only the Blood-generated Apple objects. It cannot check Accelerate declarations.

## Windows x64

Use an x64 Visual Studio developer shell with Clang, LLD, Windows SDK, Blood and a Python 3 interpreter. Use the standard [OpenBLAS 0.3.34 x64 ZIP](https://github.com/OpenMathLib/OpenBLAS/releases/tag/v0.3.34) containing `include/lapacke.h`, `lib/libopenblas.lib` and `bin/libopenblas.dll`. Set the paths in this process only. The following PowerShell commands assume that the archive was extracted to `C:\OpenBLAS`.

```powershell
$root = 'C:\OpenBLAS'
$env:INCLUDE = "$root\include;$env:INCLUDE"
$env:LIB = "$root\lib;$env:LIB"
$env:PATH = "$root\bin;$env:PATH"
$env:OPENBLAS_NUM_THREADS = "1"
blood test --engine native --release
blood run checks_accelerated.sweep.main --release
python tools/verify.py --bench | Set-Content -Encoding utf8 windows-x64.json
```

Use the import library and DLL from the same archive. The tested import library selects symbols by ordinal. A different DLL with the same filename can give a different binding. Confirm the host Blood build sees the intended include and library paths and loads that exact DLL. Windows is an experimental Blood target in this release.

## Chromium

Install `wasm-ld`, Python 3, the Playwright Python package and Chromium. For a managed Chromium installation, run `python3 -m playwright install chromium`. Alternatively set `CHROMIUM_BIN` to an absolute path to an installed Chromium executable. Run `python3 tools/verify.py --portable-only --browser`. The runner uses a blank headless page with minimal WASI imports for writing output and exiting. It serves no remote content.

The equivalent manual commands are below.

```bash
blood build checks_portable.main --target wasm32-wasip1 --release -o contract.wasm
blood build checks_portable.sweep.main --target wasm32-wasip1 --release -o sweep.wasm
blood build checks_portable.lu.main --target wasm32-wasip1 --release -o lu.wasm
blood build checks_portable.qr.main --target wasm32-wasip1 --release -o qr.wasm
blood build checks_portable.svd.main --target wasm32-wasip1 --release -o svd.wasm
blood build checks_portable.svd_simd.main --target wasm32-wasip1 --release -o simd.wasm
blood build checks_portable.svd_fast.main --target wasm32-wasip1 --release -o svd-fast.wasm
blood build checks_portable.eigen.main --target wasm32-wasip1 --release -o eigen.wasm
blood build checks_portable.eigen_simd.main --target wasm32-wasip1 --release -o eigen-simd.wasm
blood build checks_portable.eigen_fast.main --target wasm32-wasip1 --release -o eigen-fast.wasm
blood build checks_portable.eigen_ql.main --target wasm32-wasip1 --release -o eigen-ql.wasm
blood build checks_portable.eigen_compare.main --target wasm32-wasip1 --release -o eigen-compare.wasm
blood build checks_portable.rank.main --target wasm32-wasip1 --release -o rank.wasm
blood build checks_portable.rank_simd.main --target wasm32-wasip1 --release -o rank-simd.wasm
blood build checks_portable.refine.main --target wasm32-wasip1 --release -o refine.wasm
blood build checks_portable.panel.main --target wasm32-wasip1 --release -o panel.wasm
blood build checks_portable.lu_panel.main --target wasm32-wasip1 --release -o lu-panel.wasm
blood build checks_portable.qr_panel.main --target wasm32-wasip1 --release -o qr-panel.wasm
python3 tools/browser.py contract.wasm sweep.wasm --lu lu.wasm --qr qr.wasm --svd svd.wasm simd.wasm --svd-fast svd-fast.wasm \
  --eigen eigen.wasm eigen-simd.wasm eigen-ql.wasm --eigen-fast eigen-fast.wasm --eigen-compare eigen-compare.wasm --rank rank.wasm rank-simd.wasm \
  --refine refine.wasm --panel panel.wasm --lu-panel lu-panel.wasm --qr-panel qr-panel.wasm
```

## ABI and storage

[The LAPACK POTRF contract](https://www.netlib.org/lapack/explore-html/d2/d09/group__potrf_ga84e90859b02139934b166e579dd211d4.html) overwrites one triangle in column-major storage. A row-major matrix and its column-major transpose share offsets and the same leading dimension. The adapter asks LAPACK for upper storage when Blood asks for lower, and vice versa. The factors are transposes, so the result already occupies the requested triangle. This shortcut depends on symmetry and the triangular output. The [QR provider](QR.md) packs active entries into column-major scratch and queries each routine for its preferred workspace.

The C boundary checks that the declared LAPACK integer size is 32 bits. It cannot check a separately loaded binary against its headers. Both Linux and Windows use the LAPACKE column-major `_work` calls. The Cholesky factor stays in place. POTRS in the native Blood layer packs the RHS as columns of length n, except for a contiguous single column. The C bridge receives this buffer and uses the same swapped UPLO as POTRF. General LU packs the entire active matrix and any RHS in column-major order. It passes one-based LP64 pivots directly. See [LU storage and numerical safeguards](LU.md).

The [thin SVD provider](SVD.md) uses GESDD with JOBZ=S. It packs a private copy of the input and queries the vendor work array length. The [symmetric eigenvalue provider](Eigen.md) packs the selected triangle into the column-major lower triangle and queries both real and integer workspace lengths for SYEVD. The [direct GELSD driver](Rank.md) packs B into columns of length `max(m,n)` and requests the vendor workspace before solving. The [refinement loop](Refinement.md) uses existing GETRF, GETRS, POTRF and POTRS bindings. The optional POSIX comparison of vendor DSGESV and DSPOSV builds separately. Vendor routines may allocate internally. Only the optional native package authorizes the 24 foreign functions. Installing trusted, ABI-compatible numerical libraries remains the host's responsibility.

## Cross-build checks from Linux

The 0.14.0 object checks use `checks_portable.svd_fast.main`, `checks_portable.svd_fast_timing.main`, `checks_portable.eigen_ql.main` and `checks_portable.eigen_ql_timing.main` from the root workspace. For each entry and each target `macos-arm64` and `windows-x64`, emit IR and compile every shard with the exact flags from Blood's manifest. The following example uses Bash, Clang 19 and a fresh output directory.

```bash
target=macos-arm64
entry=checks_portable.eigen_ql.main
dir="ir-$target-$entry"
blood build "$entry" --release --target "$target" --emit ir -o "$dir"
read -r -a flags <<< "$(sed -n 's/^cflags: //p' "$dir/MANIFEST.txt")"
for source in "$dir"/*.ll; do
    clang "${flags[@]}" -c "$source" -o "$source.o" || exit 1
done
```

For the Windows bridge probe, set `OPENBLAS_DIR` to the extracted x64 ZIP root and `MINGW_INCLUDE` to the MinGW-w64 common include directory on Linux. The GNU compatibility option lets the MSVC-targeting compiler consume those test headers. This probe builds a DLL without a runtime entry point. It verifies symbol resolution only. The new floating-point argument needs the MSVC `_fltused` marker. A normal application links the CRT. The isolated link check supplies that marker locally because it explicitly excludes the CRT.

```bash
clang --target=x86_64-pc-windows-msvc -fms-runtime-lib=dll -fgnuc-version=4.2.1 \
  -isystem "$MINGW_INCLUDE" -I"$OPENBLAS_DIR/include" -O3 \
  -c lapack/native/bridge.c -o bridge.obj
printf 'int _fltused = 0x9875;\n' | clang --target=x86_64-pc-windows-msvc -x c -c -o marker.obj -
lld-link /dll /noentry /nodefaultlib /out:probe.dll \
  /export:blapack_spotrf /export:blapack_dpotrf /export:blapack_spotrs /export:blapack_dpotrs \
  /export:blapack_sgetrf /export:blapack_dgetrf /export:blapack_sgetrs /export:blapack_dgetrs \
  /export:blapack_sgesv /export:blapack_dgesv \
  /export:blapack_sgeqrf /export:blapack_dgeqrf /export:blapack_sgeqp3 /export:blapack_dgeqp3 \
  /export:blapack_sorgqr /export:blapack_dorgqr /export:blapack_sormqr /export:blapack_dormqr \
  /export:blapack_sgesdd /export:blapack_dgesdd \
  /export:blapack_ssyevd /export:blapack_dsyevd \
  /export:blapack_sgelsd /export:blapack_dgelsd bridge.obj marker.obj "$OPENBLAS_DIR/lib/libopenblas.lib"
objdump -p probe.dll
objdump -p "$OPENBLAS_DIR/bin/libopenblas.dll" | grep -E 'LAPACKE_[ds](potr[fs]|getr[fs]|gesv|geqrf|geqp3|orgqr|ormqr|gesdd|syevd|gelsd)_work$'
```
