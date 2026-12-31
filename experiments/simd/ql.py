"""Replay the 0.13.0 QL rotation and compare with checked row kernels."""
import argparse
import hashlib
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

OLD = "e9828b1f8c63f78453cad4ea085d039899bc9f81"
NAMES = ("previous", "plain", "named", "checked", "extracted", "helper", "rows", "native")


def variant(old, name, ws):
    root = old if name in NAMES[:4] else ROOT
    ws.mkdir()
    for part in ("lapack", "checks", "tests", "examples"):
        shutil.copytree(root / part, ws / part)
    shutil.copy(root / "workspace.blood", ws)
    path = ws / "lapack/src/eigen_ql.blood"
    rot = ws / "lapack/src/rot.blood"
    if name == "extracted":
        # New SYMV/SYR2 with the earlier explicit SIMD rotation.
        shutil.copy(old / "lapack/src/eigen_ql.blood", path)
    elif name == "helper":
        # Identical layout checks in a shared, fallible span helper.
        data = rot.read_text()
        start = data.index("    // Keep the two-row", data.index("pub fn drot_rows("))
        stop = data.index("    for i in 0..n {", start)
        rot.write_text(data[:start] + "    span(2,n,ld,a.len())?\n" + data[stop:])
    elif name in ("plain", "named", "checked"):
        data = path.read_text()
        start = data.index("    let cv =", data.index("priv fn rotate_basis("))
        stop = data.index("    for i in (n/4*4)..n {", start)
        test = "    assert y+n<=qt.len()\n" if name == "checked" else ""
        data = data[:start] + test + data[stop:].replace("(n/4*4)..n", "0..n", 1)
        if name == "named":
            data = data.replace("let r = qt[y+i]", "let k = y+i\n        let r = qt[k]", 1)
            data = data.replace("qt[y+i] =", "qt[k] =", 1)
        path.write_text(data)


def prepare(old, tmp, ir):
    if 'version: "0.13.0"' not in (old / "lapack/package.blood").read_text():
        raise ValueError(f"Supply a clean archive of {OLD}")
    if ir:
        ir.mkdir(parents=True, exist_ok=True)
    exes = {}
    grids = {}
    for name in NAMES:
        print(f"Checking {name}", file=sys.stderr, flush=True)
        ws = tmp / ("ws-" + name)
        variant(old, name, ws)
        verify.ROOT = ws
        prefix = "checks_accelerated.eigen" if name == "native" else "checks_portable.eigen_ql"
        grid = verify.build(tmp, prefix + ".main", name + "-grid")
        output = verify.run(grid)[0]
        eigen.validate(json.loads(output))
        grids[name] = hashlib.sha256(output.encode()).hexdigest()
        if name != "native" and grids[name] != grids["previous"]:
            raise ValueError(f"Changed observations in {name}")
        entry = prefix + "_timing.main"
        exes[name] = verify.build(tmp, entry, name)
        if ir and name != "native":
            verify.run(verify.BLOOD, "build", entry, "--release", "--emit", "ir", "-o", ir / name)
    verify.ROOT = ROOT
    return exes, grids


def measure(exes, kind, n, job, names, rounds):
    records = {p: [] for p in names}
    errors = {}
    for r in range(rounds):
        i = r % len(names)
        for p in names[i:] + names[:i]:
            rec = eigen.measure(verify.run, exes[p], kind, n, job)
            group = "native" if p == "native" else "blood"
            metrics = {k: rec[k] for k in eigen.METRICS[:4] +
                       ("max_blood_bytes", "max_blood_allocs", "max_buffer_copies")}
            if errors.setdefault(group, metrics) != metrics:
                raise ValueError(f"Changed metrics in {p} at {kind} {n} {job}")
            records[p].append(rec["times_ns"])
    medians = {p: statistics.median(map(statistics.median, rows)) for p, rows in records.items()}
    print(kind, n, job, medians, file=sys.stderr, flush=True)
    return dict(precision=kind, n=n, job=job, times_ns=records, median_ns=medians, metrics=errors)


def run(old, ir):
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    with tempfile.TemporaryDirectory() as td:
        exes, grids = prepare(old, Path(td), ir)
        print("Measuring", file=sys.stderr, flush=True)
        trials = [measure(exes, "f64", n, "vectors", NAMES, len(NAMES)) for n in (127, 128, 256)]
        for kind, n, job in (("f64", 128, "values"), ("f32", 128, "values"), ("f32", 128, "vectors")):
            trials.append(measure(exes, kind, n, job, ("previous", "rows", "native"), 9))
    sources = [Path("lapack/src") / f for f in
               ("rot.blood", "symmetric.blood", "eigen_ql.blood", "eigen_reduce.blood")]
    sources.extend([Path("tests/shared/src/eigen_timing.blood"), Path("experiments/simd/ql.py")])
    return dict(previous=OLD, blood=" ".join(verify.run(verify.BLOOD, "--version")).strip(),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                grid_sha256=grids, timings=trials,
                source_sha256={p.as_posix(): hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                               for p in sources})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--ir", type=Path, help="Keep release IR for inspection")
    args = parser.parse_args()
    print(json.dumps(run(args.previous.resolve(), args.ir.resolve() if args.ir else None), allow_nan=False))
