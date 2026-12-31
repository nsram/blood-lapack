# Where one thread spends its time in native QR

On the same 512 × 512 input, **39%** of the DGEQRF samples reached the main matrix multiplication kernel. In DGEQP3, **67%** landed in matrix–vector kernels and their private helpers. Column pivoting changes the work that can be delayed and grouped. The two routines deserve separate benchmarks.

## Follow the implementation

The Linux [bridge](../../lapack/native/bridge.c) calls LAPACKE's column-major work routines. On this host the dynamic linker resolved the QR drivers to the OpenBLAS package's `liblapack.so.3` and their BLAS calls to `libopenblas.so.0`. The [Debian packaging](https://sources.debian.org/src/openblas/0.3.29%2Bds-3/debian/patches/no-embedded-lapack.patch/) takes LAPACK objects from the system build and replaces selected routines. Reading only the OpenBLAS tag would have missed a difference in the unblocked reflector code.

- [DGEQRF](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgeqrf.f#L214-L275) factors a panel with DGEQR2. DLARFT builds a triangular factor for the reflectors. [DLARFB](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlarfb.f#L248-L303) applies them as a group. Its left, forward, column-wise case uses three triangular multiplies and, when rows remain below the panel, two matrix multiplies.
- [DGEQP3](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgeqp3.f#L275-L351) starts with column norms. [DLAQPS](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlaqps.f#L226-L351) uses several matrix–vector products to keep pivot selection and the current row up to date, then a matrix multiply for the trailing block. It downdates norm estimates and recomputes unreliable ones. The final unblocked steps use DLAQP2. [QrRef](../../lapack/src/qr_core.blood) recomputes all candidate norms at each free pivot. These policies differ in both cost and rounding near ties.
- In the Linux binary, DGEQR2 and DLAQP2 call [DLARF1F](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlarf1f.f#L236-L256), which treats the first reflector entry as one. The [OpenBLAS 0.3.29 tree](https://github.com/OpenMathLib/OpenBLAS/blob/8795fc7985635de1ecf674b87e2008a15097ffab/lapack-netlib/SRC/dgeqr2.f#L178-L196) uses DLARF there. The [0.3.34 tree](https://github.com/OpenMathLib/OpenBLAS/blob/e0166008be8e466242aa76b2ff75ce3f0fbf574a/lapack-netlib/SRC/dgeqr2.f#L177-L194) uses DLARF1F. The installed ILAVER reports 3.12.0, as do both reference releases 3.12.0 and 3.12.1. The links above use 3.12.1 to explain the observed calls.

The GEQRF, GEQP3, LARFB and LAQPS Fortran files matched byte for byte between the two OpenBLAS tags in both precisions. On the Windows 0.3.34 x64 DLL, we mapped export RVAs and inspected direct calls with `objdump`. DGEQRF contains calls to DGEQR2, DLARFT and DLARFB. DGEQP3 contains calls to DLAQPS and DLAQP2. This establishes available paths only. All samples below come from Linux. Apple Accelerate's internal implementation remains unverified.

## Samples in the Linux bridge

Debian liblapacke 3.12.1-6, libopenblas0-pthread 0.3.29+ds-3, AMD EPYC 9V74, logical CPU 2. OpenBLAS selected the Cooperlake kernel family and reported one thread. ILAENV returned a panel width of 32 and a crossover of 128 for these square DGEQRF inputs. Dynamic bindings at order 128 showed the unblocked path in each routine. At 256 and 512 they also showed DLARFB or DLAQPS.

| Routine | Order | Calls | All samples | AXPY kernel | Main GEMM kernel | GEMV kernels and helpers |
|---|---:|---:|---:|---:|---:|---:|
| DGEQRF | 128 | 10,000 | 834 | 453 | 0 | 245 |
| DGEQRF | 256 | 1,800 | 717 | 143 | 174 | 64 |
| DGEQRF | 512 | 400 | 1,221 | 90 | 476 | 50 |
| DGEQRF | 1,024 | 90 | 1,542 | 31 | 817 | 43 |
| DGEQP3 | 128 | 10,000 | 1,012 | 463 | 0 | 263 |
| DGEQP3 | 256 | 1,800 | 958 | 106 | 69 | 552 |
| DGEQP3 | 512 | 400 | 1,658 | 34 | 269 | 1,115 |
| DGEQP3 | 1,024 | 90 | 2,431 | 7 | 461 | 1,784 |

The [profiler](../scaling/profile.c) uses the [timing input](../../tests/shared/src/qr_grid.blood) with seed 2411, no duplicated columns and no fixed pivots. A 1 ms CPU timer records the instruction address inside the bridge. Workspace query, allocation, input restoration and the public Blood layer are outside the sample window. These are sample counts, subject to timer noise and aliasing. Other work includes packing, triangular multiplies, small GEMM kernels and the QR routines themselves. At 512, DLARFB itself accounted for 274 DGEQRF samples.

**Why the private helpers matter.** At 512, only 64 DGEQP3 samples resolved directly to the exported GEMV kernels. A further 1,051 landed in private functions called directly by those kernels. We matched each direct call target to the start of an ELF unwind range and counted addresses inside the range. This identifies code used by GEMV without relying on the closest exported name. It does not reconstruct a caller stack. Thirteen addresses remained unattributed. The [evidence file](native.json) records SHA-256 hashes, call targets, range boundaries, private helper offsets, bindings and counts.

## Reproduce on Linux x86-64

Use Bash in the repository root. Select an available logical CPU. Confirm with `ldd` that the LAPACK library belongs to the intended OpenBLAS installation. Historical profiler hashes refer to the [0.9.0](https://github.com/nsram/blood-lapack/blob/v0.9.0/experiments/scaling/profile.c) and [0.10.0](https://github.com/nsram/blood-lapack/blob/v0.10.0/experiments/scaling/profile.c) versions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
clang -std=c11 -O3 experiments/scaling/profile.c lapack/native/bridge.c \
  -llapacke -Wl,--no-as-needed -l:liblapack.so.3 -lopenblas -lm -ldl -o "$out/profile"
ldd "$out/profile"
for op in geqrf geqp3; do
  for pair in "128 10000" "256 1800" "512 400" "1024 90"; do
    read -r n reps <<< "$pair"
    taskset -c 2 "$out/profile" "$n" "$reps" "$op" > "$out/$op-$n.log"
  done
  taskset -c 2 env LD_DEBUG=bindings "$out/profile" 512 25 "$op" \
    > /dev/null 2> "$out/$op.bind"
done
blas=$(ldd "$out/profile" | awk '$1=="libopenblas.so.0" {print $3}')
sha256sum "$blas"
for name in dgemv_t_COOPERLAKE dgemv_n_COOPERLAKE; do
  objdump -d --disassemble="$name" "$blas" | grep call
done
readelf -wf "$blas" > "$out/frames"
```

To reproduce the GEMV count for this binary, run the following after the commands above. With a different build, rederive ranges from that build's direct calls and unwind entries. Symbols and addresses vary by architecture and installation.

```bash
python3 - "$blas" "$out" <<'PY'
import hashlib, json, sys
from pathlib import Path
binary, folder = map(Path, sys.argv[1:])
data = json.loads(Path('experiments/qr/native.json').read_text())
assert hashlib.sha256(binary.read_bytes()).hexdigest() == data['binary_sha256']['libopenblas.so.0']
ranges = data['gemv_helper_ranges_relative_to_libopenblas_end_exclusive']
def gemv(symbol):
    if symbol in ranges:
        return True
    if not symbol.startswith('libopenblas.so.0+0x'):
        return False
    pc = int(symbol.split('+')[1], 16)
    return any(int(a,16) <= pc < int(b,16) for spans in ranges.values() for a,b in spans)
for log in sorted(folder.glob('geq*.log')):
    samples = log.read_text().splitlines()
    print(log.stem, sum(map(gemv, samples)), 'of', len(samples))
PY
```
