"""Optional 100-decimal-digit check of symmetric eigenvalues for rounded inputs.

Blood receives only matrix bit patterns. Compare full and values-only spectra
to mpmath.eigsy. Compare scalar and SIMD output bits as a separate diagnostic.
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

from eigen import EPS, PROVIDERS, WITH_FAST
from verify import BLOOD, ROOT


def examples():
    return {
        "weak28": [[1, 2**-28], [2**-28, 0]],
        "weak60": [[1, 2**-60], [2**-60, 0]],
        "indefinite": [[3, -4, 7, 2], [-4, -2, 6, 1], [7, 6, -5, 9], [2, 1, 9, -1]],
        "repeated": [[(4 if i == j else 0)-1 for j in range(8)] for i in range(8)],
        "path": [[2 if i == j else -1 if abs(i-j) == 1 else 0 for j in range(13)] for i in range(13)],
        "wilkinson": [[abs(i-7) if i == j else int(abs(i-j) == 1) for j in range(15)] for i in range(15)],
        "hilbert8": [[1/(i+j+1) for j in range(8)] for i in range(8)],
        "hilbert12": [[1/(i+j+1) for j in range(12)] for i in range(12)],
    }


def prepare(extended=False):
    calls, refs = [], []
    for typ in EPS:
        fmt = ">f" if typ == "f32" else ">d"
        prefix = "s" if typ == "f32" else "d"
        suffix = ".to_u64()" if typ == "f32" else ""
        matrices = examples()
        if extended:
            delta = 2**(-13 if typ == "f32" else -27)
            matrices["cancel"] = [[1+delta, 1], [1, 1-delta]]
        for name, rows in matrices.items():
            n = len(rows)
            raw = [struct.pack(fmt, x) for row in rows for x in row]
            numbers = [struct.unpack(fmt, b)[0] for b in raw]
            matrix = mp.matrix([numbers[i*n:(i+1)*n] for i in range(n)])
            refs.append((name, typ, n, list(mp.eigsy(matrix, eigvals_only=True))))
            literals = ",".join(f"std.{typ}.from_bits(0x{b.hex()})" for b in raw)
            calls.append(f"""        {{
            let a = [{literals}]
            let d = Vec.filled<{typ}>({n},0.0)
            let q = Vec.filled<{typ}>({n*n},0.0)
            lapack.Eigen.{prefix}syevd(.Lower,{n},a,{n},mut d,mut q,{n})?
            for v in d {{ result.push(v.to_bits(){suffix}) }}
            lapack.Eigen.{prefix}syevd_values(.Upper,{n},a,{n},mut d)?
            for v in d {{ result.push(v.to_bits(){suffix}) }}
            for v in q {{ result.push(v.to_bits(){suffix}) }}
        }}""")
    return "\n".join(calls), refs


def run(ws, provider, calls):
    kind = WITH_FAST[provider][0]
    layer = {"scalar": "lapack.EigenRef", "simd": "lapack.EigenSimd", "fast": "lapack.EigenFast",
             "ql": "lapack.EigenQl", "native": "lapack.native.Sys, lapack.native.EigenLive"}[provider]
    scope = "checks_" + kind
    entry = scope + ".eigen_reference_" + provider + ".main"
    source = f"""namespace {scope}
pub fn {entry}() fails {{ lapack.Error, std.sys.IoError }} {{
    let result: Vec<u64> = []
    provide {{ {layer} }} {{
{calls}
    }}
    provide {{ std.sys.Host }} {{ std.sys.Stdio.write_out(std.json.encode(result))? }}
}}
"""
    (ws / "checks" / kind / "src" / f"eig_{provider}.blood").write_text(source, encoding="utf-8")
    exe = ws / (provider + (".exe" if os.name == "nt" else ""))
    subprocess.run([BLOOD, "build", entry, "--release", "-o", exe], cwd=ws,
                   check=True, stdout=subprocess.DEVNULL)
    return json.loads(subprocess.check_output([exe], cwd=ws))


def compare(bits, refs):
    if len(bits) != sum(n*(n+2) for _, _, n, _ in refs):
        raise ValueError("Incomplete eigenvalue output")
    start = 0
    rows = []
    for name, typ, n, expected in refs:
        fmt = ">f" if typ == "f32" else ">d"
        end = start+n*(n+2)
        raw = [struct.unpack(fmt, x.to_bytes(struct.calcsize(fmt), "big"))[0] for x in bits[start:end]]
        start = end
        if not all(map(math.isfinite, raw)):
            raise ValueError("Nonfinite result")
        weakest = min(range(n), key=lambda i: abs(expected[i]))
        row = dict(matrix=name, precision=typ, n=n, nearest_zero=mp.nstr(expected[weakest], 32))
        for job, actual in (("vectors", raw[:n]), ("values", raw[n:2*n])):
            err = float(mp.norm([x-y for x, y in zip(actual, expected)]) / mp.norm(expected))
            if actual != sorted(actual) or err > 50*n*EPS[typ]:
                raise ValueError(f"Eigenvalue verification failed {name} {typ} {job} {err}")
            relative = float(abs((actual[weakest]-expected[weakest])/expected[weakest]))
            if name.startswith("weak") and relative > (1e-5 if typ == "f32" else 1e-12):
                raise ValueError(f"Lost small eigenvalue {name} {typ} {job} {relative}")
            row[job] = dict(spectrum_error=err, computed=actual[weakest], relative_error=relative)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable-only", action="store_true")
    parser.add_argument("--fast", action="store_true", help="also test lapack.EigenFast and lapack.EigenQl")
    opts = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    mp.mp.dps = 100
    calls, refs = prepare(opts.fast)
    output = {}
    with tempfile.TemporaryDirectory(prefix="eigen-reference-") as td:
        ws = Path(td)
        shutil.copyfile(ROOT / "workspace.blood", ws / "workspace.blood")
        for folder in ("lapack", "checks", "examples", "tests"):
            shutil.copytree(ROOT / folder, ws / folder, ignore=shutil.ignore_patterns(".blood", ".git"))
        for name in (WITH_FAST if opts.fast else PROVIDERS):
            if name != "native" or not opts.portable_only:
                output[name] = run(ws, name, calls)
    results = {k: compare(raw, refs) for k, raw in output.items()}
    mismatches = sum(a != b for a, b in zip(output["scalar"], output["simd"]))
    report = dict(mpmath=mp.__version__, digits=mp.mp.dps, providers=results,
                  compared_elements=len(output["scalar"]), bit_mismatches=mismatches)
    if opts.fast:
        report["fast_bit_mismatches"] = sum(a != b for a, b in zip(output["simd"], output["fast"]))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
