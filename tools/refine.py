"""Check iterative refinement and compare plain, same-precision and mixed solves."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import statistics
import tempfile

ORDERS = (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65)
ROUTINES = ("LU", "LU-T", "SPD-L", "SPD-U")
MODES = ("f32", "f64", "mixed")
JOBS = ("plain32", "plain64", "refined32", "refined64", "mixed")
BENCH = (32, 128, 256)


def validate(rows):
    expected = {(n, r, pad, op, mode) for n in ORDERS for r in (1, 3) for pad in (0, 3)
                for op in range(4) for mode in range(3)}
    actual = {(s["n"], s["nrhs"], s["pad"], s["op"], s["mode"]) for s in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Incomplete or duplicate refinement grid")
    summary = {"cases": rows}
    for mode, label in enumerate(MODES):
        eps = 2**-23 if mode == 0 else 2**-52
        subset = [s for s in rows if s["mode"] == mode]
        for s in subset:
            if (not all(len(s[k]) == s["nrhs"] for k in ("initial", "final_berr", "steps"))
                    or not all(0 <= s[k] <= 50*s["n"]*eps for k in ("residual", "forward"))
                    or type(s["fallback"]) is not bool or (mode != 2 and s["fallback"])):
                raise ValueError(f"Invalid refinement observation {s}")
            for start, end, steps in zip(s["initial"], s["final_berr"], s["steps"], strict=True):
                if (not 0 <= end <= start <= 1.00000000000001 or end > eps/2
                        or type(steps) is not int or not 0 <= steps <= (5 if mode == 0 else 10)
                        or (steps == 0) != (start == end)):
                    raise ValueError(f"Invalid per-column refinement history {s}")
        if mode == 2 and any(not any(s["op"] == op and not s["fallback"] for s in subset)
                             for op in range(4)):
            raise ValueError("No successful mixed pass for at least one matrix operation")
        steps = [v for s in subset for v in s["steps"]]
        stats = summary[label] = dict(systems=len(subset), columns=len(steps),
                                     histogram={str(k): v for k, v in sorted(Counter(steps).items())},
                                     fallbacks=sum(s["fallback"] for s in subset))
        for k in ("initial", "final_berr"):
            stats[k] = max(max(s[k]) for s in subset)
        for k in ("residual", "forward"):
            stats[k] = max(s[k] for s in subset)
    return summary


def measure(run, exe, n, rhs, op, job):
    row = json.loads(run(exe, str(n), str(rhs), str(op), str(job))[0])
    times = row["times_ns"]
    eps = 2**-23 if job in (0, 2) else 2**-52
    if ((row["n"], row["nrhs"], row["op"], row["job"]) != (n, rhs, op, job)
            or len(times) != 11 or not all(type(t) is int and t > 0 for t in times)
            or not all(0 <= row[k] <= 50*n*eps for k in ("residual", "forward"))
            or not 0 <= row["max_steps"] <= (0 if job < 2 else 5 if job == 2 else 10)
            or (row["fallback"] and job != 4)):
        raise ValueError(f"Invalid refinement timing {row}")
    q1, median, q3 = statistics.quantiles(times, n=4, method="inclusive")
    row.update(method=JOBS[job], routine=ROUTINES[op], warmups=3, samples=len(times),
               median_ns=median, min_ns=min(times), max_ns=max(times), mean_ns=statistics.mean(times),
               stdev_ns=statistics.stdev(times), q1_ns=q1, q3_ns=q3)
    row["peak_rss_bytes"] = row["peak_rss_bytes"] or None
    return row


def exercise(tmp, results, build, run, libraries, *, portable=False, detailed=True, rounds=1):
    programs = {}
    for kind in (["portable"] if portable else ["portable", "accelerated"]):
        prefix = f"checks_{kind}.refine"
        grid = build(tmp, prefix+".main", "refine-"+kind)
        data = results[kind] = dict(grid_bytes=grid.stat().st_size, timings=[])
        if libraries:
            data["libraries"] = libraries(grid, kind)
        data["accuracy"] = validate(json.loads(run(grid)[0]))
        if not detailed:
            data["accuracy"].pop("cases")
        if rounds:
            exe = build(tmp, prefix+"_timing.main", "refine-timing-"+kind)
            programs[kind] = exe
            data["timing_bytes"] = exe.stat().st_size
            if libraries:
                data["timing_libraries"] = libraries(exe, kind)
    for index in range(rounds):
        names = list(programs)
        if index % 2:
            names.reverse()
        jobs = list(range(len(JOBS)))
        start = index % len(jobs)
        for op in (0, 2):
            for n in BENCH:
                for rhs in (1, 4):
                    for job in jobs[start:]+jobs[:start]:
                        for name in names:
                            rec = measure(run, programs[name], n, rhs, op, job)
                            rec["round"] = index+1
                            results[name]["timings"].append(rec)


if __name__ == "__main__":
    import verify
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--portable-only", action="store_true")
    opts = parser.parse_args()
    if opts.rounds < 1:
        parser.error("--rounds must be positive")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    report = {"blood": " ".join(verify.run(verify.BLOOD, "--version")).strip(), "refine": {}}
    with tempfile.TemporaryDirectory(prefix="refine-") as td:
        exercise(Path(td), report["refine"], verify.build, verify.run, verify.libraries,
                 portable=opts.portable_only, detailed=False, rounds=opts.rounds)
    print(json.dumps(report, indent=2, allow_nan=False))
