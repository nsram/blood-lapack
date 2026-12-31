"""Check rank, minimum-norm solutions and pseudoinverses, then compare solve costs."""
import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile

PROVIDERS = {"scalar": ("portable", "rank"), "simd": ("portable", "rank_simd"),
             "gesdd": ("accelerated", "rank"), "gelsd": ("accelerated", "gelsd")}
SHAPES = ((2, 2), (4, 2), (2, 4), (6, 7), (9, 5), (15, 15), (17, 17),
          (18, 31), (31, 18), (33, 33), (48, 37), (37, 48), (65, 49), (49, 65))
EPS = {"f32": 2**-23, "f64": 2**-52}
METRICS = {"fits": ("forward", "stationarity"), "pinv": ("apa", "pap", "ap_sym", "pa_sym", "solution")}
BENCH = ((32, 16), (64, 64), (32, 64))


def validate(data, direct=False):
    summary = {"cases": data}
    for group, metrics in METRICS.items():
        rows = data[group]
        if direct and group == "pinv":
            if rows:
                raise ValueError("Direct GELSD does not return a pseudoinverse")
            continue
        expected = {(m, n, pad, single, rank, r)
                    for m, n in SHAPES for pad in (0, 3) for single in (False, True)
                    for rank in (min(m, n), 3*min(m, n)//4)
                    for r in ((1, 4) if group == "fits" else (None,))}
        actual = {(c["m"], c["n"], c["pad"], c["single"], c["rank"], c.get("nrhs")) for c in rows}
        if len(rows) != len(expected) or actual != expected:
            raise ValueError(f"Incomplete or duplicate {group} grid")
        summary[group] = {}
        for typ, eps in EPS.items():
            subset = [c for c in rows if c["single"] == (typ == "f32")]
            for c in subset:
                if not all(0 <= c[k] <= 50*max(c["m"], c["n"])*eps for k in metrics):
                    raise ValueError(f"Out-of-tolerance {group} check {c}")
            stats = summary[group][typ] = {k: max(c[k] for c in subset) for k in metrics}
            stats.update(count=len(subset), worst_fraction=max(
                max(c[k] for k in metrics)/(50*max(c["m"], c["n"])*eps) for c in subset))
    return summary


def measure(run, exe, typ, m, n, nrhs, job):
    row = json.loads(run(exe, typ, str(m), str(n), str(nrhs), job)[0])
    times = row["times_ns"]
    if ((row["m"], row["n"], row["nrhs"], row["single"], row["reuse"], row["rank"]) !=
            (m, n, nrhs, typ == "f32", job == "reuse", 3*min(m, n)//4)
            or len(times) != 11 or not all(type(t) is int and t > 0 for t in times)
            or not all(0 <= row[k] <= 50*max(m, n)*EPS[typ] for k in METRICS["fits"])):
        raise ValueError(f"Invalid rank benchmark {row}")
    q1, median, q3 = statistics.quantiles(times, n=4, method="inclusive")
    row.update(precision=typ, job=job, warmups=3, samples=len(times), median_ns=median,
               min_ns=min(times), max_ns=max(times), mean_ns=statistics.mean(times),
               stdev_ns=statistics.stdev(times), q1_ns=q1, q3_ns=q3)
    row["peak_rss_bytes"] = row["peak_rss_bytes"] or None
    return row


def exercise(tmp, results, build, run, libraries, *, portable=False, detailed=True, rounds=1):
    executables = {}
    for name, (kind, module) in PROVIDERS.items():
        if portable and kind == "accelerated":
            continue
        prefix = f"checks_{kind}.{module}"
        grid = build(tmp, prefix + ".main", "rank-" + name)
        data = results[name] = dict(grid_bytes=grid.stat().st_size, timings=[])
        if libraries:
            data["libraries"] = libraries(grid, kind)
        data["accuracy"] = validate(json.loads(run(grid)[0]), name == "gelsd")
        if not detailed:
            data["accuracy"].pop("cases")
        if rounds:
            exe = build(tmp, prefix + "_timing.main", "rank-timing-" + name)
            data["timing_bytes"] = exe.stat().st_size
            if libraries:
                data["timing_libraries"] = libraries(exe, kind)
            executables[name] = exe
    names = list(executables)
    for r in range(rounds):
        start = r % len(names)
        for typ in EPS:
            for m, n in BENCH:
                for nrhs in (1, 4):
                    for job in (("solve", "reuse") if r % 2 == 0 else ("reuse", "solve")):
                        group = {}
                        for name in names[start:]+names[:start]:
                            if name == "gelsd" and job == "reuse":
                                continue
                            rec = measure(run, executables[name], typ, m, n, nrhs, job)
                            rec["round"] = r+1
                            group[name] = rec
                        for name, rec in group.items():
                            rec["speedup_vs_scalar"] = group["scalar"]["median_ns"] / rec["median_ns"]
                            results[name]["timings"].append(rec)


if __name__ == "__main__":
    import verify
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--portable-only", action="store_true")
    opts = parser.parse_args()
    if opts.rounds < 1:
        parser.error("--rounds must be positive")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    report = {"blood": " ".join(verify.run(verify.BLOOD, "--version")).strip(), "rank": {}}
    with tempfile.TemporaryDirectory(prefix="rank-") as td:
        exercise(Path(td), report["rank"], verify.build, verify.run, verify.libraries,
                 portable=opts.portable_only, detailed=False, rounds=opts.rounds)
    print(json.dumps(report, indent=2, allow_nan=False))
