# How much of the SVD gap survives inside LAPACK?

At 128 × 128, one Linux library took **13.11 ms for one-sided Jacobi and 2.29 ms for divide and conquer**. Both drivers used one thread, f64, the same dense matrix and both sets of thin singular vectors. The 5.73× ratio measures a change of native driver. It shows why the Blood Jacobi to native GESDD ratio alone cannot measure compiler overhead.

## Hold the library fixed

The [standalone control](jacobi.c) calls LAPACKE directly. DGESDD with `JOBZ='S'` is the thin SVD used by the [package bridge](../../lapack/native/bridge.c). DGESVJ with `'G','U','V'` provides a second one-sided Jacobi implementation for this experiment. It overwrites A with U and returns V. We apply its singular value scale and transpose V before checking the factors.

| Input | DGESDD ms | DGESVJ ms | Jacobi / GESDD | Jacobi sweeps |
|---|---:|---:|---:|---:|
| 128 × 32 | 0.205 | 0.565 | 2.76× | 7 |
| 64 × 64 | 0.507 | 1.907 | 3.77× | 7 |
| 128 × 128 | 2.286 | 13.111 | 5.73× | 8 |
| 256 × 256 | 11.784 | 76.386 | 6.48× | 8 |

[Raw timings, errors, profiles and hashes](native.json) · AMD EPYC 9V74 · CPU 2 · Clang 19.1.7 · LAPACKE 3.12.1 · Debian OpenBLAS 0.3.29 pthread, Cooperlake dispatch. Each of two processes ran four rounds with alternating driver order, three warmups and 11 measurements per driver. The table uses the median of eight round medians. At order 128 the round medians ranged from 1.90 to 6.19 ms for DGESDD and 10.21 to 22.27 ms for DGESVJ on the shared host. We kept every round.

The input matches the [Blood timing grid](../../tests/shared/src/svd_timing.blood), seed 2411. Only the column-major `*_work` calls are timed. Input restoration, allocation, workspace queries and validation are outside the timer. Blood's public timings include provider setup and any layout conversion. Every round checked the last spectrum for order and range, then checked relative reconstruction and both normalized orthogonality errors against 50 × m × eps64. The largest measured error was 4.95 × 10⁻¹⁵. These dense cases say little about relative accuracy in weak directions.

## What the source and samples show

The dynamic linker resolved both drivers to the OpenBLAS package's `liblapack.so.3` and the BLAS operations to `libopenblas.so.0`. [Debian builds LAPACK separately](https://sources.debian.org/src/openblas/0.3.29%2Bds-3/debian/patches/no-embedded-lapack.patch/). The links below follow Reference LAPACK 3.12.1 for the algorithm. Binary hashes, symbol bindings and CPU samples identify the actual build.

- [DGESDD](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesdd.f#L922-L941) reduces the square input to bidiagonal form. [Path 5s](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesdd.f#L1038-L1059) calls DBDSDC to solve that problem, then DORMBR twice to recover the singular vectors. The [tall case](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesdd.f#L760-L837) first uses QR, reducing the expensive SVD to a smaller square matrix.
- [DGESVJ](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesvj.f#L825-L885) tiles the pivot pairs and swaps columns. It uses [DDOT, modified rotations or paired scaled additions](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesvj.f#L891-L1049). It can update lengths algebraically and [recompute them after cancellation](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesvj.f#L1109-L1141). Blood's [original sweep](../../lapack/src/svd_core.blood) visits pairs in cyclic order and measures both lengths after each rotation. The two Jacobi drivers have different convergence tests and arithmetic.

The [profiler](../scaling/profile.c) ran separately. It requests a CPU sample every millisecond inside the selected call. Counts are sampled program counters. They omit caller time spent in callees.

| Order | DGESDD samples | DLASD3 + DLASD4 | DGEMM family | DGESVJ samples | DAXPY + DROTM | DDOT including helper |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 1,587 | 377 | 152 | 1,437 | 631 | 217 |
| 128 | 1,438 | 341 | 212 | 1,628 | 891 | 233 |
| 256 | 1,315 | 223 | 314 | 1,807 | 1,201 | 325 |

At order 128, 54.7% of DGESVJ samples landed in DAXPY and DROTM. Dot products accounted for 14.3%. The [Blood experiment](../../lapack/src/svd_fast.blood) combines a rotation, two new squared lengths and the next dot product in one traversal. Measuring the rounded entries directly preserves the earlier SIMD reduction order. A useful test for any reusable paired rotation is a case where rounding the sine before the subtraction leaves a cancellation residue. The native profile alone cannot predict the benefit of fusion in Blood.

Counts use symbol prefixes. Looking only at `ddot` symbols would have found 18 samples at order 128. The other 215 came from an unnamed helper. On the recorded binary `ddot_k_COOPERLAKE` jumps to offset `0x2131040`. The unwind entry ends at `0x2131388`, exclusive. Its AVX-512 loop uses four packed fused accumulators, consistent with the [OpenBLAS dispatch](https://github.com/OpenMathLib/OpenBLAS/blob/8795fc7985635de1ecf674b87e2008a15097ffab/kernel/x86_64/ddot.c#L42-L43) and [kernel source](https://github.com/OpenMathLib/OpenBLAS/blob/8795fc7985635de1ecf674b87e2008a15097ffab/kernel/x86_64/ddot_microk_skylakex-2.c#L38-L94). Recheck the address range on every other build.

## Reproduce

From the repository root on Linux x86-64 with LP64 LAPACKE and OpenBLAS, choose a permitted CPU. Check the shared libraries with `ldd`.

```bash
set -e
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
libs=(-llapacke -Wl,--no-as-needed -l:liblapack.so.3 -lopenblas -lm)
clang -std=c11 -O3 -ffp-contract=off experiments/svd/jacobi.c "${libs[@]}" -o "$out/jacobi"
clang -std=c11 -O3 experiments/scaling/profile.c lapack/native/bridge.c \
    "${libs[@]}" -ldl -o "$out/profile"
ldd "$out/jacobi"
ldd "$out/profile"
for i in 1 2; do
    taskset -c 2 "$out/jacobi" > "$out/run-$i.jsonl"
done
for spec in 'gesdd 64 12000' 'gesdd 128 2400' 'gesdd 256 400' \
            'gesvj 64 3000' 'gesvj 128 550' 'gesvj 256 85'; do
    read -r driver n calls <<< "$spec"
    taskset -c 2 "$out/profile" "$n" "$calls" "$driver" > "$out/$driver-$n.log"
    sort "$out/$driver-$n.log" | uniq -c | sort -rn | head
done
for driver in gesdd gesvj; do
    taskset -c 2 env LD_DEBUG=bindings "$out/profile" 256 64 "$driver" \
        > /dev/null 2> "$out/$driver.bind"
done
blas=$(ldd "$out/profile" | awk '$1=="libopenblas.so.0" {print $3}')
sha256sum "$blas"
objdump -d --disassemble=ddot_k_COOPERLAKE "$blas" | grep jmp
readelf -wf "$blas" > "$out/frames"
python3 - "$out" <<'PY'
import collections, json, statistics, sys
from pathlib import Path
results = collections.defaultdict(list)
for file in sorted(Path(sys.argv[1]).glob('run-*.jsonl')):
    for row in map(json.loads, file.read_text().splitlines()):
        key = row['m'], row['n'], row['driver']
        results[key].append(statistics.median(row['times_ns']))
for key, values in results.items():
    assert len(values) == 8
    print(*key, statistics.median(values)/1e6, 'ms')
PY
```
