"""Build the previous SIMD solver and isolate explicit SIMD in QL rotations."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import eigen
import verify


def ordinary_loop(dest):
    dest.mkdir()
    for name in ("checks", "tests", "lapack", "examples"):
        shutil.copytree(ROOT / name, dest / name)
    shutil.copy(ROOT / "workspace.blood", dest)
    path = dest / "lapack/src/eigen_ql.blood"
    text = path.read_text()
    begin = text.index("    let cv = std.simd.f64x4.splat(c)", text.index("priv fn rotate_basis"))
    end = text.index("    for i in (n/4*4)..n {", begin)
    path.write_text(text[:begin] + text[end:].replace("(n/4*4)..n", "0..n", 1))


def run(old, ir):
    if 'version: "0.12.0"' not in (old / "lapack/package.blood").read_text():
        raise ValueError("Supply a clean 0.12.0 source directory")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    with tempfile.TemporaryDirectory(prefix="eigen-controls-") as td:
        tmp = Path(td)
        plain = tmp / "ordinary"
        ordinary_loop(plain)
        paths = {}
        grids = {}
        for name, ws, method in (("previous", old, "simd"), ("fast", ROOT, "fast"),
                                 ("ql", ROOT, "ql"), ("plain", plain, "ql")):
            verify.ROOT = ws
            entry = "checks_portable.eigen_" + method
            grid = verify.build(tmp, entry + ".main", name + "-check")
            validate = eigen.validate_fast if name == "fast" else eigen.validate
            grids[name] = validate(json.loads(verify.run(grid)[0]))["cases"]
            paths[name] = verify.build(tmp, entry + "_timing.main", name)
            if ir and method == "ql":
                ir.mkdir(parents=True, exist_ok=True)
                verify.run(verify.BLOOD, "build", entry + "_timing.main", "--release",
                           "--emit", "ir", "-o", ir / name)
        if grids["previous"] != grids["fast"] or grids["ql"] != grids["plain"]:
            raise ValueError("Paired grid observations differ")
        results = []
        names = list(paths)
        for n in (128, 256):
            for job in ("values", "vectors"):
                records = {name: [] for name in names}
                errors = {}
                for i in range(len(names)):
                    for name in names[i:]+names[:i]:
                        sample = eigen.measure(verify.run, paths[name], "f64", n, job)
                        records[name].append(sample["times_ns"])
                        metrics = {k: sample[k] for k in eigen.METRICS[:4]}
                        if errors.setdefault(name, metrics) != metrics:
                            raise ValueError("Errors changed between rounds")
                if errors["previous"] != errors["fast"] or errors["ql"] != errors["plain"]:
                    raise ValueError("Paired timing checks differ")
                medians = {k: statistics.median(map(statistics.median, v)) for k, v in records.items()}
                results.append(dict(n=n, job=job, times_ns=records, median_ns=medians, errors=errors))
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--ir", type=Path, help="keep both QL timing builds as LLVM IR")
    args = parser.parse_args()
    print(json.dumps(run(args.previous.resolve(), args.ir.resolve() if args.ir else None), allow_nan=False))
