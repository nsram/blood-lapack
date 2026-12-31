"""Optional independent SVD check using mpmath 1.3.0 at 100 decimal digits.

Send just the input bit patterns to Blood. Compute references separately on
the identical rounded matrices, including the ill-conditioned examples.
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

from svd import EPS, PROVIDERS, WITH_FAST
from verify import BLOOD, ROOT


def examples(typ):
    step = 2.0**(-13 if typ == "f32" else -28)
    decay = 16 if typ == "f32" else 40
    return {
        "weak": [[1, 1-step], [1, 1], [1, 1+step]],
        "wide": [[(7*i+5*j+i*j) % 13 - 6 for j in range(7)] for i in range(4)],
        "graded": [[((11*i+3*j+i*j) % 19 - 9)*2.0**(-decay*j) for j in range(5)]
                   for i in range(11)],
        "hilbert8": [[1/(i+j+1) for j in range(8)] for i in range(8)],
        "hilbert12": [[1/(i+j+1) for j in range(12)] for i in range(12)],
    }


def prepare():
    calls, references = [], []
    for typ in EPS:
        fmt = ">f" if typ == "f32" else ">d"
        prefix = "s" if typ == "f32" else "d"
        for name, rows in examples(typ).items():
            m, n = len(rows), len(rows[0])
            k = min(m, n)
            raw = [struct.pack(fmt, v) for row in rows for v in row]
            numbers = [struct.unpack(fmt, b)[0] for b in raw]
            a = mp.matrix([numbers[i*n:(i+1)*n] for i in range(m)])
            sigma = list(mp.svd_r(a, compute_uv=False))
            if len(sigma) != k or sigma[-1] <= 0:
                raise ValueError(f"Unexpected rank in {name}")
            references.append((name, typ, m, n, sigma))
            data = ",".join(f"std.{typ}.from_bits(0x{b.hex()})" for b in raw)
            suffix = ".to_f64()" if typ == "f32" else ""
            calls.append(f"""        {{
            let input = [{data}]
            let d = Vec.filled<{typ}>({k},0.0)
            let u = Vec.filled<{typ}>({m*k},0.0)
            let v = Vec.filled<{typ}>({k*n},0.0)
            lapack.Svd.{prefix}gesdd({m},{n},input,{n},mut d,mut u,{k},mut v,{n})?
            for value in d {{ results.push(value{suffix}) }}
        }}""")
    return "\n".join(calls), references


def run(ws, name, calls):
    kind = WITH_FAST[name][0]
    layers = dict(scalar="lapack.SvdRef", simd="lapack.SvdSimd", fast="lapack.SvdFast",
                  native="lapack.native.Sys, lapack.native.SvdLive")
    scope = "checks_" + kind
    entry = scope + ".reference_" + name + ".main"
    source = f"""namespace {scope}

pub fn {entry}() fails {{ lapack.Error, std.sys.IoError }} {{
    let results: Vec<f64> = []
    provide {{ {layers[name]} }} {{
{calls}
    }}
    provide {{ std.sys.Host }} {{ std.sys.Stdio.write_out(std.json.encode(results))? }}
}}
"""
    (ws / "checks" / kind / "src" / f"{name}_reference.blood").write_text(source, encoding="utf-8")
    exe = ws / (name + (".exe" if os.name == "nt" else ""))
    subprocess.run([BLOOD, "build", entry, "--release", "-o", exe], check=True, cwd=ws,
                   stdout=subprocess.DEVNULL)
    return json.loads(subprocess.check_output([exe], cwd=ws))


def compare(values, references):
    if len(values) != sum(len(r[-1]) for r in references):
        raise ValueError("Incomplete SVD output")
    offset = 0
    rows = []
    for name, typ, m, n, reference in references:
        actual = values[offset:offset+len(reference)]
        offset += len(reference)
        if not all(math.isfinite(x) and x >= 0 for x in actual) or sorted(actual, reverse=True) != actual:
            raise ValueError("Invalid singular values")
        error = float(mp.norm([x-y for x, y in zip(actual, reference)]) / mp.norm(reference))
        weakest = float(abs(actual[-1]-reference[-1])/reference[-1])
        # Only the weak pair has an explicit relative bound on its last value.
        # Report the other relative errors even if a tiny mode is unreliable.
        if error > 50 * max(m, n) * EPS[typ] or (name == "weak" and weakest > (0.005 if typ == "f32" else 1e-6)):
            raise ValueError(f"{name} {typ} failed with spectrum error {error}, last error {weakest}")
        rows.append(dict(matrix=name, precision=typ, m=m, n=n, spectrum_error=error,
                         reference_min=mp.nstr(reference[-1], 32), computed_min=actual[-1],
                         min_relative_error=weakest))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable-only", action="store_true")
    parser.add_argument("--fast", action="store_true", help="also test lapack.SvdFast")
    args = parser.parse_args()
    mp.mp.dps = 100
    calls, refs = prepare()
    result = {"mpmath": mp.__version__, "decimal_digits": mp.mp.dps, "providers": {}}
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    with tempfile.TemporaryDirectory(prefix="svd-reference-") as td:
        ws = Path(td)
        shutil.copyfile(ROOT / "workspace.blood", ws / "workspace.blood")
        for folder in ("lapack", "examples", "checks", "tests"):
            shutil.copytree(ROOT / folder, ws / folder, ignore=shutil.ignore_patterns(".blood", ".git"))
        for name in (WITH_FAST if args.fast else PROVIDERS):
            if args.portable_only and name == "native":
                continue
            result["providers"][name] = compare(run(ws, name, calls), refs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
