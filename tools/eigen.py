"""Validate SYEVD grids and time values-only and full eigenpair jobs separately."""
import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile

ORDERS = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 25, 31, 32, 33, 48, 64, 65)
PROVIDERS = {"scalar": ("portable", "eigen"), "simd": ("portable", "eigen_simd"),
             "native": ("accelerated", "eigen")}
WITH_FAST = dict(PROVIDERS, fast=("portable", "eigen_fast"), ql=("portable", "eigen_ql"))
EPS = {"f32": 2**-23, "f64": 2**-52}
METRICS = ("spectrum", "residual", "reconstruction", "orthogonality", "values_only", "projector")
BENCH = (16, 64, 128)


def validate(rows):
    expected = set()
    for single, exponent in ((True, 30), (False, 300)):
        families = [(i, 0) for i in range(6)] + [(0, -exponent), (0, exponent)]
        expected.update((n, single, upper, pad, family, power) for n in ORDERS
                        for upper in (False, True) for pad in (0, 3) for family, power in families)
    keys = {(r["n"], r["single"], r["upper"], r["pad"], r["family"], r["power"]) for r in rows}
    if len(rows) != len(expected) or keys != expected:
        raise ValueError("Incomplete or duplicate symmetric eigenvalue grid")
    summary = {"cases": rows}
    for typ, eps in EPS.items():
        group = [r for r in rows if r["single"] == (typ == "f32")]
        for r in group:
            if not all(0 <= r[k] <= 50*r["n"]*eps for k in METRICS):
                raise ValueError(f"Symmetric eigenvalue check outside tolerance {r}")
        summary[typ] = {k: max(r[k] for r in group) for k in METRICS}
        summary[typ].update(count=len(group), worst_fraction=max(
            max(r[k] for k in METRICS)/(50*r["n"]*eps) for r in group))
    return summary


def validate_fast(record):
    # Two designs, both triangles and precisions. Include value guards and
    # only the n-1 padding gaps in each minimally sized eigenvector span.
    sizes = set(ORDERS + BENCH + (63, 127))
    values = 8*sum(n+1 for n in sizes)
    counts = dict(matrices=8*len(sizes), values=values, values_only=values,
                  vectors=8*sum(n*n+3*(n-1) for n in sizes))
    if any(type(record.get(k)) is not int or record[k] != v for k, v in counts.items()):
        raise ValueError("Incomplete EigenFast bit comparison with EigenSimd")
    return {**validate(record["cases"]), "comparison": counts}


def comparison(rows):
    sizes = (1, 4, 5, 7, 16, 17, 33, 65)
    expected = {(n, single, upper) for n in sizes for single in (False, True) for upper in (False, True)}
    if len(rows) != len(expected) or {(r["n"], r["single"], r["upper"]) for r in rows} != expected:
        raise ValueError("Incomplete or duplicate eigenvector comparison")
    counts = {"elements": 0, "mismatches": 0, "cases": rows}
    for row in rows:
        n = row["n"]
        for key, size in (("values", n), ("vectors", n*n), ("values_only", n)):
            if type(row[key]) is not int or not 0 <= row[key] <= size:
                raise ValueError(f"Invalid mismatch count {row}")
            counts["elements"] += size
            counts["mismatches"] += row[key]
    return counts


def measure(run, exe, typ, n, job):
    r = json.loads(run(exe, typ, str(n), job)[0])
    times = r["times_ns"]
    vectors = job == "vectors"
    if ((r["n"], r["single"], r["vectors"]) != (n, typ == "f32", vectors)
            or len(times) != 11 or not all(type(t) is int and t > 0 for t in times)
            or not all(0 <= r[k] <= 50*n*EPS[typ] for k in METRICS[:4])):
        raise ValueError(f"Invalid SYEVD timing {r}")
    if not vectors:
        for k in METRICS[1:4]:
            r[k] = None
    q1, median, q3 = statistics.quantiles(times, n=4, method="inclusive")
    r.update(precision=typ, job=job, warmups=3, samples=len(times), median_ns=median,
             min_ns=min(times), max_ns=max(times), mean_ns=statistics.mean(times),
             stdev_ns=statistics.stdev(times), q1_ns=q1, q3_ns=q3)
    r["peak_rss_bytes"] = r["peak_rss_bytes"] or None
    return r


def exercise(tmp, results, build, run, libraries, *, portable=False, detailed=True, rounds=1,
             providers=PROVIDERS):
    executables = {}
    for name, (kind, module) in providers.items():
        if portable and kind == "accelerated":
            continue
        prefix = f"checks_{kind}.{module}"
        grid = build(tmp, prefix + ".main", "eigen-" + name)
        data = results[name] = dict(grid_bytes=grid.stat().st_size, timings=[])
        if libraries:
            data["libraries"] = libraries(grid, kind)
        check = validate_fast if name == "fast" else validate
        data["accuracy"] = check(json.loads(run(grid)[0]))
        if not detailed:
            data["accuracy"].pop("cases")
        if rounds:
            exe = build(tmp, prefix + "_timing.main", "eigen-timing-" + name)
            data["timing_bytes"] = exe.stat().st_size
            if libraries:
                data["timing_libraries"] = libraries(exe, kind)
            executables[name] = exe
    # Change both the starting provider and job order in successive rounds.
    names = list(executables)
    for r in range(rounds):
        start = r % len(names)
        jobs = ("values", "vectors") if r % 2 == 0 else ("vectors", "values")
        for typ in EPS:
            for n in BENCH:
                for job in jobs:
                    group = {}
                    for name in names[start:]+names[:start]:
                        rec = measure(run, executables[name], typ, n, job)
                        rec["round"] = r+1
                        group[name] = rec
                    for name, rec in group.items():
                        rec["speedup_vs_scalar"] = group["scalar"]["median_ns"] / rec["median_ns"]
                        results[name]["timings"].append(rec)


if __name__ == "__main__":
    import verify
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--portable-only", action="store_true")
    parser.add_argument("--fast", action="store_true", help="also test lapack.EigenFast and lapack.EigenQl")
    opts = parser.parse_args()
    if opts.rounds < 1:
        parser.error("expected at least one round")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    report = {"blood": " ".join(verify.run(verify.BLOOD, "--version")).strip(), "eigen": {}}
    with tempfile.TemporaryDirectory(prefix="eigen-") as td:
        exercise(Path(td), report["eigen"], verify.build, verify.run, verify.libraries,
                 portable=opts.portable_only, detailed=False, rounds=opts.rounds,
                 providers=WITH_FAST if opts.fast else PROVIDERS)
    print(json.dumps(report, indent=2, allow_nan=False))
