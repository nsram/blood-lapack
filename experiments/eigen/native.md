# What does the symmetric eigenvalue driver change?

On one Linux thread, switching from classical QR/QL (DSYEV) to the [package driver](../../lapack/native/bridge.c) (DSYEVD) cut the 128 × 128 eigenvector solve from **3.86 to 1.39 ms**. Values alone took about **0.60 ms** either way. Both native drivers use the same reduction and values-only solver. They differ in how they compute vectors.

## Same input, library and precision

| n | Values DSYEV ms | Values DSYEVD ms | Vectors DSYEV ms | Vectors DSYEVD ms | Vector time ratio |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.1505 | 0.1527 | 0.6212 | 0.3752 | 1.66× |
| 128 | 0.6084 | 0.5978 | 3.8592 | 1.3942 | 2.77× |
| 256 | 2.4516 | 2.4468 | 28.6153 | 6.1435 | 4.66× |

The [control](native.c) measures f64 column-major LAPACKE `_work` calls with the lower triangle. The input matched the [Blood benchmark](../../tests/shared/src/eigen_timing.blood) byte for byte at all six orders below. I checked the zero-padded lower triangle against the f64 bit patterns from Blood 0.0.28 at `dd24f577cd13feef7b6c0c18fae4faee6d6e74bf`. The ratio isolates driver choice on this dataset. It cannot attribute the full Blood-to-native difference to either algorithms or code generation.

Each entry is the median of six round medians. Each round alternates the first job and rotates the two drivers and a separate phase replay. Each gets three warmups and eleven measured calls, excluding query, allocation, input restoration and checks. The last result of every group passed finite ascending spectrum and relative spectrum checks, plus normalized AQ − QΛ residual and orthogonality for vectors. All errors were below 4.26 × 10⁻¹⁵ at a limit of 50 n ε. Host noise was substantial. At 128 the DSYEV vector round medians ranged from 3.55 to 7.74 ms. [All observations](native.json) are retained.

## Where the drivers spend time

| n | Values reduction ms | DSTERF ms | Vectors reduction ms | DSTEDC ms | DORMTR ms |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.0701 | 0.0708 | 0.0744 | 0.2001 | 0.0788 |
| 128 | 0.2905 | 0.2506 | 0.2989 | 0.7697 | 0.2792 |
| 256 | 1.3454 | 0.9442 | 1.3777 | 2.9727 | 1.7021 |

These are separate medians from replaying the main DSYEVD phases with its workspace partition. This ordinary-scale input lets the replay omit the driver's norm check, scaling logic and final vector copy. Phase medians need not sum to driver time.

- [DSYTRD](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dsytrd.f#L345-L366) reduces the lower triangle to a tridiagonal. [DSYTD2](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dsytd2.f#L282-L307) generates a reflector, computes a symmetric matrix-vector product and updates one triangle with a rank-two correction. That is a practical first implementation in Blood. Larger problems use DLATRD panels and DSYR2K updates before the unblocked tail. The installed ILAENV returned block size and crossover 32. Dynamic bindings showed DLATRD and DSYR2K at n = 33 and above, absent at 16 and 32.
- [DSYEVD](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dsyevd.f#L319-L334) calls DSTERF for values alone. At 128 the profiler sampled DSTERF 627/1,566 times and the lower DSYMV kernel 227 times. The vector job calls [DSTEDC](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dstedc.f#L315-L425) then DORMTR to apply the stored reflectors. Small tridiagonal subproblems use DSTEQR. Above the local cutoff of 25, larger unreduced blocks use DLAED0. Its binding appeared at 32 and above, absent at 16. At 128, DLAED3 and DLAED4 together accounted for 535/1,709 samples.
- [DSYEV](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dsyev.f#L250-L263) instead forms Q with DORGTR and updates it during [DSTEQR](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dsteqr.f#L287-L390). This is the closer comparator for an implicit QL implementation. LAPACK can reverse direction and handles two-by-two blocks directly. [DLASR](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlasr.f#L346-L375) applies adjacent rotations to contiguous columns, equivalent to adjacent rows of a row-major Qᵀ. It took **1,527/2,344** samples for DSYEV vectors at 128 versus **74/1,709** for DSYEVD. At 256 the shares were 77.5% and 1.3%.

For Blood maintainers, a pair of contiguous, disjoint mutable slices with a rotation operation is a useful SIMD target. Each lane updates two elements using both original values. Preserve the order between rotations that share a row. This library's `dlasr_` disassembly contains 48 scalar `mulsd` instructions and no packed double multiply. Those are static counts for one binary. A SIMD gain needs its own measurement. Divide and conquer also changes how often the full vector matrix is touched.

## Reproduce on Linux

The run used AMD EPYC 9V74, CPU 2, Clang 19.1.7, LP64 LAPACKE 3.12.1 and Debian OpenBLAS 0.3.29 pthread (Cooperlake). ILAVER reported 3.12.0. Links above point to pinned reference code for interpretation. The JSON records the separate source and binary hashes. The [profiler](../scaling/profile.c) samples instruction pointers inside calls with a 1 ms CPU timer. These counts estimate hot locations and can suffer sampling bias. Loader bindings support path identification only.

Run in Bash from the repository root with LAPACKE, LAPACK and OpenBLAS development files installed. Check `ldd` for library selection. Adjust CPU affinity as needed.

```bash
set -eu
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
libs=(-llapacke -Wl,--no-as-needed -l:liblapack.so.3 -lopenblas -lm)
clang -std=c11 -O3 -ffp-contract=off experiments/eigen/native.c "${libs[@]}" -o "$out/control"
clang -std=c11 -O3 -ffp-contract=off experiments/scaling/profile.c lapack/native/bridge.c \
    "${libs[@]}" -ldl -o "$out/prof"
ldd "$out/prof"
for n in 16 32 33 64 128 256; do
    taskset -c 2 "$out/control" "$n" --input > "$out/$n.bin"
    if (( n >= 64 )); then taskset -c 2 "$out/control" "$n" > "$out/$n.jsonl"; fi
    for mode in syevd-values syevd-vectors syev-vectors; do
        LD_DEBUG=bindings taskset -c 2 "$out/prof" "$n" "$((n<64 ? 4000 : 64))" "$mode" \
            < "$out/$n.bin" > /dev/null 2> "$out/bindings-$mode-$n"
    done
done
for spec in 'syev-vectors 64 8500' 'syev-vectors 128 1900' 'syev-vectors 256 260' \
            'syevd-values 64 40000' 'syevd-values 128 10400' 'syevd-values 256 2600' \
            'syevd-vectors 64 20000' 'syevd-vectors 128 4700' 'syevd-vectors 256 1150'; do
    set -- $spec
    taskset -c 2 "$out/prof" "$2" "$3" "$1" < "$out/$2.bin" > "$out/$1-$2.log"
    sort "$out/$1-$2.log" | uniq -c | sort -rn | head
done
objdump --disassemble=dlasr_ "$(ldd "$out/prof" | awk '/liblapack\.so\.3/ {print $3}')"
```
