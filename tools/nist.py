"""Optional NIST StRD check. Read four original .dat files from a local directory.

Only observations enter the temporary Blood programs. The certified estimates
and residual sums of squares are used in Python after the fits have finished.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BLOOD = os.getenv("BLOOD", "blood")
# Number of rows, raw response + predictors, columns including the intercept.
MODELS = {"Norris": (36, 2, 2), "Pontius": (40, 2, 3),
          "Longley": (16, 7, 7), "Wampler2": (21, 2, 6)}


def read_model(path, shape):
    raw = path.read_bytes()
    text = raw.decode("ascii").replace("\r\n", "\n")
    header, table = re.split(r"^Data:\s+y\s+x[^\n]*\n", text, maxsplit=1, flags=re.M)
    rows = [[float(v) for v in line.split()] for line in table.splitlines() if line.strip()]
    m, width, n = shape
    if len(rows) != m or any(len(row) != width or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError(f"Unexpected observations in {path.name}")
    coeffs = [float(v) for v in re.findall(r"^ +B\d+\s+(\S+)", header, re.M)]
    rss = float(re.search(r"^Residual\s+\d+\s+(\S+)", header, re.M)[1])
    if len(coeffs) != n or not all(math.isfinite(x) and x for x in coeffs) or not (0 <= rss < math.inf):
        raise ValueError(f"Unexpected certificate in {path.name}")
    return dict(rows=rows, sha256=hashlib.sha256(raw).hexdigest(), coefficients=coeffs, rss=rss)


HARNESS = r"""namespace SCOPE

@derive(std.Json)
priv struct Fit { rank: u64, coefficients: Vec<f64>, rss: f64, response_ss: f64 }

priv fn fit(m: u64,width: u64,n: u64,data: [f64]) -> Fit needs { SERVICE } fails { lapack.Error } {
    let a = Vec.filled<f64>(m*n,1.0)
    let b = Vec.filled<f64>(m,0.0)
    for i in 0..m {
        b[i] = data[i*width]
        for j in 1..n {
            if width==2 { a[i*n+j] = a[i*n+j-1]*data[i*width+1] }
            else { a[i*n+j] = data[i*width+j] }
        }
    }
    let x = Vec.filled<f64>(n,0.0)
    // Optional change of units for these full-column-rank StRD models only.
    let scaled = a.clone()
    let scale = Vec.filled<f64>(n,1.0)
    if SCALE {
        for j in 0..n {
            for i in 0..m {
                while a[i*n+j].abs()>scale[j] { scale[j] *= 2.0 }
            }
            for i in 0..m { scaled[i*n+j] /= scale[j] }
        }
    }
    let rank = DRIVER(m,n,1,scaled,n,b,1,mut x,1,1e-15)?
    for j in 0..n { x[j] /= scale[j] }
    let rss = 0.0f64
    let response_ss = 0.0f64
    for i in 0..m {
        let y = 0.0f64
        for j in 0..n { y += a[i*n+j]*x[j] }
        let d = b[i]-y
        rss += d*d
        response_ss += b[i]*b[i]
    }
    Fit { rank, coefficients: move x, rss, response_ss }
}

pub fn SCOPE.nist.main() fails { lapack.Error, std.sys.IoError } {
    let results: Vec<Fit> = []
    provide { LAYER } {
CALLS
    }
    provide { std.sys.Host } {
        std.sys.Stdio.write_out("${std.json.encode(results)}\n")?
    }
}
"""


def run(ws, kind, layer, models, scaled, svd=False):
    scope = "checks_" + kind
    calls = []
    for name, (m, width, n) in MODELS.items():
        values = [repr(v) + "f64" for row in models[name]["rows"] for v in row]
        calls.append(f"        results.push(fit({m},{width},{n},[" + ",".join(values) + "])?)")
    code = HARNESS.replace("SCOPE", scope).replace("LAYER", layer).replace("CALLS", "\n".join(calls))
    code = code.replace("SERVICE", "lapack.Gelsd" if svd else "lapack.Qr")
    code = code.replace("DRIVER", "lapack.Gelsd.dgelsd" if svd else "lapack.dleast_squares")
    code = code.replace("SCALE", "true" if scaled else "false")
    (ws / "checks" / kind / "src" / "nist.blood").write_text(code, encoding="utf-8")
    exe = ws / (kind + (".exe" if os.name == "nt" else ""))
    subprocess.run([BLOOD, "build", scope+".nist.main", "--release", "-o", exe],
                   check=True, cwd=ws, stdout=subprocess.DEVNULL)
    return json.loads(subprocess.check_output([exe], cwd=ws))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--portable-only", action="store_true")
    parser.add_argument("--qr-panel", action="store_true", help="also test single-thread QrPanel")
    parser.add_argument("--svd", action="store_true", help="also test SVD solves and direct GELSD")
    parser.add_argument("--scale-columns", action="store_true",
                        help="power-of-two column scaling for the full-rank NIST models only")
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    models = {name: read_model(args.directory / (name+".dat"), shape) for name, shape in MODELS.items()}
    with tempfile.TemporaryDirectory(prefix="lapack-nist-") as td:
        ws = Path(td)
        shutil.copyfile(ROOT / "workspace.blood", ws / "workspace.blood")
        for folder in ("lapack", "examples", "checks", "tests"):
            shutil.copytree(ROOT / folder, ws / folder, ignore=shutil.ignore_patterns(".blood", ".git"))
        results = {"portable": run(ws, "portable", "lapack.QrRef", models, args.scale_columns)}
        if args.qr_panel:
            results["qr_panel"] = run(ws, "portable", "lapack.QrPanel", models, args.scale_columns)
        if not args.portable_only:
            results["accelerated"] = run(ws, "accelerated", "lapack.native.Sys, lapack.native.QrLive", models, args.scale_columns)
        if args.svd:
            results["scalar"] = run(ws, "portable", "lapack.SvdRef, lapack.GelsdRef", models, args.scale_columns, True)
            results["simd"] = run(ws, "portable", "lapack.SvdSimd, lapack.GelsdRef", models, args.scale_columns, True)
            if not args.portable_only:
                results["gesdd"] = run(ws, "accelerated",
                                       "lapack.native.Sys, lapack.native.SvdLive, lapack.GelsdRef", models, args.scale_columns, True)
                results["gelsd"] = run(ws, "accelerated", "lapack.native.Sys, lapack.native.GelsdLive", models, args.scale_columns, True)
    passed = True
    for kind, fits in results.items():
        for (name, model), fit in zip(models.items(), fits, strict=True):
            errors = [abs(v-ref)/abs(ref) for v, ref in
                      zip(fit["coefficients"], model["coefficients"], strict=True)]
            fit["max_coefficient_relative_error"] = max(errors)
            if model["rss"]:
                metric = abs(fit["rss"]-model["rss"])/model["rss"]
                fit["rss_relative_error"] = metric
            else:
                metric = math.sqrt(fit["rss"]/fit["response_ss"])
                fit["relative_residual"] = metric
            fit["dataset"] = name
            fit["passed"] = (fit["rank"] == MODELS[name][2] and max(errors) <= 1e-7
                             and metric <= (1e-8 if model["rss"] else 1e-12))
            passed &= fit["passed"]
    report = {"passed": passed, "scale_columns": args.scale_columns, "rtol": 1e-15, "sha256": {k: v["sha256"] for k, v in models.items()},
              "results": results}
    print(json.dumps(report, indent=2, allow_nan=False))
    if not passed:
        raise SystemExit("NIST check outside the documented tolerance")


if __name__ == "__main__":
    main()
