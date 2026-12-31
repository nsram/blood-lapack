"""Optional independent 100-digit comparison on the actual binary inputs.

Pass input bits and tolerance only to temporary Blood programs. Compute thin
SVD, truncation, minimum-norm answers and pseudoinverses in mpmath separately.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import mpmath as mp

from verify import BLOOD, ROOT, PRECISIONS

LAYERS = {"scalar": "lapack.SvdRef", "simd": "lapack.SvdSimd",
          "gesdd": "lapack.native.Sys, lapack.native.SvdLive",
          "gelsd": "lapack.native.Sys, lapack.native.GelsdLive"}


def examples(single):
    h = 4 if single else 6
    tol = 1e-5 if single else 1e-12
    yield "qr_split", [[1, 1], [0, 1.5e-6]], [0, 1.5e-6], 1e-6
    yield "retained", [[1, 1], [0, 0.01]], [1, -2], tol
    yield "tall", [[1, 0], [1, 2], [1, 3], [1, 7]], [3, 1, 0, 8], tol
    yield "wide", [[1, 1, 0, 1], [2, 1, -1, 3]], [1, 2], tol
    yield "duplicate", [[1, 2, 1], [3, 1, 3], [1, -1, 1], [0, 2, 0]], [1, 2, 4, 8], tol
    yield "repeated", [[0, -4, 0], [4, 0, 0], [0, 0, 0.5]], [1, -1, 3], 0.2
    yield "zero", [[0, 0], [0, 0]], [1, -1], tol
    yield "hilbert", [[1/(i+j+1) for j in range(h)] for i in range(h)], [(-1)**i for i in range(h)], tol


def prepare(direct):
    calls, refs = [], []
    for typ in PRECISIONS:
        single = typ == "f32"
        fmt, prefix, widen = (">f", "s", ".to_u64()") if single else (">d", "d", "")
        for name, rows, b, tol in examples(single):
            m, n = len(rows), len(rows[0])
            data = [struct.pack(fmt, v) for row in rows for v in row] + [struct.pack(fmt, v) for v in b]
            bits = [f"std.{typ}.from_bits(0x{v.hex()})" for v in data]
            rounded = [struct.unpack(fmt, v)[0] for v in data]
            a = mp.matrix([rounded[i*n:(i+1)*n] for i in range(m)])
            rhs = mp.matrix(rounded[m*n:])
            u, d, vt = mp.svd_r(a)
            rank = sum(v > tol*d[0] for v in d)
            inv = vt.T * mp.diag([1/d[j] if j < rank else 0 for j in range(len(d))]) * u.T
            refs.append((typ, name, m, n, tol, rank, d, inv, rhs))
            if direct:
                operation = f"""let rank = lapack.Gelsd.{prefix}gelsd({m},{n},1,a,{n},b,1,mut x,1,{tol})?
            result.push(rank)"""
            else:
                operation = f"""let f = lapack.{prefix}factor_svd({m},{n},a,{n})?
            let fit = lapack.{prefix}svd_solve(f,1,b,1,mut x,1,{tol})?
            let p = Vec.filled<{typ}>({m*n},0.0)
            let info = lapack.{prefix}svd_pinv(f,mut p,{m},{tol})?
            result.push(fit.rank)
            result.push(info.rank)
            result.push(info.condition2.to_bits())
            result.push(info.rcond2.to_bits())
            result.push(info.retained_condition2.to_bits())
            for v in p {{ result.push(v.to_bits(){widen}) }}"""
            calls.append(f"""        {{
            let a = [{",".join(bits[:m*n])}]
            let b = [{",".join(bits[m*n:])}]
            let x = Vec.filled<{typ}>({n},0.0)
            {operation}
            for v in x {{ result.push(v.to_bits(){widen}) }}
        }}""")
    return "\n".join(calls), refs


def run(ws, provider, calls):
    kind = "portable" if provider in ("scalar", "simd") else "accelerated"
    entry = f"checks_{kind}.rank_ref_{provider}.main"
    source = f"""namespace checks_{kind}
pub fn {entry}() fails {{ lapack.Error, std.sys.IoError }} {{
    let result: Vec<u64> = []
    provide {{ {LAYERS[provider]} }} {{
{calls}
    }}
    provide {{ std.sys.Host }} {{ std.sys.Stdio.write_out(std.json.encode(result))? }}
}}
"""
    path = ws / "checks" / kind / "src" / f"rank_ref_{provider}.blood"
    path.write_text(source, encoding="utf-8")
    exe = ws / (provider + (".exe" if os.name == "nt" else ""))
    subprocess.run([BLOOD, "build", entry, "--release", "-o", exe], cwd=ws,
                   check=True, stdout=subprocess.DEVNULL)
    return json.loads(subprocess.check_output([exe], cwd=ws))


def compare(stream, refs, direct):
    bits = iter(stream)

    def read(typ="f64"):
        fmt = ">f" if typ == "f32" else ">d"
        return struct.unpack(fmt, next(bits).to_bytes(struct.calcsize(fmt), "big"))[0]

    rows = []
    for typ, name, m, n, tol, rank, d, inv, b in refs:
        if next(bits) != rank or (not direct and next(bits) != rank):
            raise ValueError(f"Incorrect rank for {name} {typ}")
        kept = d[0]/d[rank-1] if rank else 1
        limit = min(0.01, float(50*max(m, n)*PRECISIONS[typ]*kept))
        row = dict(matrix=name, precision=typ, m=m, n=n, rtol=tol, rank=rank, limit=limit)
        if not direct:
            cond, recip, effective = read(), read(), read()
            p = mp.matrix([[read(typ) for _ in range(m)] for _ in range(n)])
            row["pinv_error"] = float(mp.norm(p-inv)/(mp.norm(inv) or 1))
            if rank:
                row["effective_error"] = float(abs(effective/kept-1))
            elif effective != math.inf or cond != math.inf or recip != 0:
                raise ValueError("Incorrect zero spectrum")
            # A rounded zero singular value need not be exactly zero.
            if name not in ("duplicate", "zero"):
                true_cond = d[0]/d[len(d)-1]
                row["condition2"] = cond
                row["condition_error"] = float(abs(cond/true_cond-1))
                row["reciprocal_error"] = float(abs(recip*true_cond-1))
        x = mp.matrix([read(typ) for _ in range(n)])
        expected = inv*b
        err = mp.norm(x-expected)
        row["solution_error"] = float(err/(mp.norm(inv)*mp.norm(b) or 1))
        row["relative_to_x"] = float(err/(mp.norm(expected) or 1))
        if name == "qr_split":
            row.update(x=[float(v) for v in x], reference=[mp.nstr(v, 26) for v in expected],
                       sigma_ratio=mp.nstr(d[1]/d[0], 26))
        if not all(0 <= v <= limit for k, v in row.items() if k.endswith("_error")):
            raise ValueError(f"Reference check outside tolerance {row}")
        rows.append(row)
    if next(bits, None) is not None:
        raise ValueError("Unexpected trailing answers")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable-only", action="store_true")
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    mp.mp.dps = 100
    report = dict(mpmath=mp.__version__, decimal_digits=mp.mp.dps, results={})
    with tempfile.TemporaryDirectory(prefix="rank-") as td:
        ws = Path(td)
        shutil.copyfile(ROOT / "workspace.blood", ws / "workspace.blood")
        for folder in ("lapack", "examples", "checks", "tests"):
            shutil.copytree(ROOT / folder, ws / folder, ignore=shutil.ignore_patterns(".blood", ".git"))
        for provider in LAYERS:
            if args.portable_only and provider not in ("scalar", "simd"):
                continue
            direct = provider == "gelsd"
            calls, refs = prepare(direct)
            report["results"][provider] = compare(run(ws, provider, calls), refs, direct)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
