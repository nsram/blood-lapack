"""Build and exercise Blood. Python drives programs and summarizes their output."""
import argparse
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOOD = os.getenv("BLOOD", "blood")
PORTABLE_TESTS = 88
WORKSPACE_TESTS = 160
KERNEL_TESTS = 13
PRECISIONS = {"f32": 2**-23, "f64": 2**-52}
ORDERS = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 63, 64,
          65, 95, 96, 97, 127, 128, 129, 191, 192, 193, 255, 256, 257)
OUT = ROOT / "ci-results"
CI = False


def run(*command):
    if CI:
        print("+", *command, file=sys.stderr, flush=True)
    start = time.monotonic()
    p = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       encoding="utf-8", errors="replace")
    if CI:
        with (OUT / "commands.log").open("a", encoding="utf-8") as f:
            print("+", *command, file=f)
            print(p.stdout, p.stderr, f"exit {p.returncode}, {time.monotonic()-start:.3f} s", file=f)
    if p.returncode:
        raise RuntimeError(f"{command} failed ({p.returncode})\n{p.stdout}\n{p.stderr}")
    return p.stdout.strip(), p.stderr.strip()


def tests(expected, *args):
    start = time.monotonic()
    text = " ".join(run(BLOOD, "test", *args))
    counts = dict(re.findall(r"\b(executed|passed|failed|skipped|refused)=(\d+)", text))
    counts = {key: int(value) for key, value in counts.items()}
    if counts.get("passed") != expected or counts.get("executed") != expected or any(
            counts.get(key, 0) for key in ("failed", "skipped", "refused")):
        raise RuntimeError(f"Expected {expected} passes\n{text}")
    counts["wall_seconds"] = time.monotonic() - start
    return counts


def build(tmp, entry, name, wasm=False):
    path = tmp / (name + (".wasm" if wasm else ".exe" if os.name == "nt" else ""))
    flags = ["--target", "wasm32-wasip1"] if wasm else []
    run(BLOOD, "build", entry, "--release", *flags, "-o", path)
    return path


def sweep_result(exe):
    record = json.loads(run(exe)[0])
    return check_sweep(record, CI)


def check_sweep(record, detailed):
    summary = record["summary"] if detailed else record
    if summary["factorizations"] != 744:
        raise ValueError(f"Incomplete sweep {summary}")
    for typ in PRECISIONS:
        if not 0 <= summary["worst_fraction_" + typ] <= 1:
            raise ValueError(f"Failed reconstruction {summary}")
    if detailed:
        cases = record["cases"]
        expected = {(n, seed, n+pad, upper) for n in ORDERS for seed in (1, 7661, 62026)
                    for pad in (0, 3) for upper in (False, True)}
        keys = {(c["n"], c["seed"], c["ld"], c["upper"]) for c in cases}
        if len(cases) != len(expected) or keys != expected:
            raise ValueError("Incomplete or duplicate matrix grid")
        for typ, eps in PRECISIONS.items():
            errors = [c[typ + "_error"] for c in cases]
            fractions = [e / (50 * c["n"] * eps) for e, c in zip(errors, cases)]
            if not all(0 <= x <= 1 for x in fractions):
                raise ValueError(f"Out-of-tolerance {typ} reconstruction")
            if not math.isclose(max(errors), summary["worst_"+typ], rel_tol=1e-12) or not math.isclose(
                    max(fractions), summary["worst_fraction_"+typ], rel_tol=1e-12):
                raise ValueError(f"Inconsistent {typ} residual summary")
            summary["median_"+typ] = statistics.median(errors)
            summary["worst_case_"+typ] = cases[errors.index(max(errors))]
        summary["cases"] = cases
    return summary


def solve_result(rows):
    orders = (1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129)
    expected = {(n, r, pad, upper, single)
                for n in orders for r in (1, 3, 8) for pad in (0, 3)
                for upper in (False, True) for single in (False, True)}
    keys = {(c["n"], c["nrhs"], c["pad"], c["upper"], c["single"]) for c in rows}
    if len(rows) != len(expected) or keys != expected:
        raise ValueError("Incomplete or duplicate solve grid")
    summary = {"solves": len(rows)}
    for typ, eps in PRECISIONS.items():
        selected = [c for c in rows if c["single"] == (typ == "f32")]
        for metric in ("residual", "forward"):
            if not all(0 <= c[metric] <= 50*c["n"]*eps for c in selected):
                raise ValueError(f"Out-of-tolerance {typ} solve {metric}")
            summary[f"worst_{metric}_{typ}"] = max(c[metric] for c in selected)
            summary[f"median_{metric}_{typ}"] = statistics.median(c[metric] for c in selected)
    summary["cases"] = rows
    return summary


LU_ROUTINES = ("getrf", "getrs", "getrsT", "gesv")


def lu_result(rows):
    orders = (1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 97, 129)
    rect = {(1, 37), (3, 7), (15, 18), (17, 33), (31, 48), (65, 97)}
    shapes = {(n, n) for n in orders} | rect | {(n, m) for m, n in rect}
    base = {(m, n, 0, 0) for m, n in shapes}
    base.update((n, n, op, r) for n in orders for op in (1, 2, 3) for r in (1, 3, 8))
    expected = {(*case, pad, single) for case in base for pad in (0, 3) for single in (True, False)}
    actual = {(c["m"], c["n"], c["op"], c["nrhs"], c["pad"], c["single"]) for c in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Incomplete or duplicate LU grid")
    summary = {"observations": len(rows), "cases": rows}
    for op, routine in enumerate(LU_ROUTINES):
        stats = summary[routine] = {}
        for typ, eps in PRECISIONS.items():
            group = [c for c in rows if c["op"] == op and c["single"] == (typ == "f32")]
            stats[typ] = {"count": len(group)}
            for metric in ("residual", "forward") if op else ("residual",):
                if not all(0 <= c[metric] <= 50*max(c["m"], c["n"])*eps for c in group):
                    raise ValueError(f"Out-of-tolerance {typ} {routine} {metric}")
                stats[typ][metric] = max(c[metric] for c in group)
    return summary


QR_ROUTINES = ("geqrf", "geqp3")


def qr_result(data):
    shapes = ((1, 1), (1, 5), (7, 1), (2, 3), (4, 2), (3, 3), (7, 13), (13, 7), (15, 15),
              (16, 16), (17, 17), (17, 25), (25, 17), (31, 33), (33, 31), (32, 32), (33, 33),
              (48, 35), (35, 48), (64, 64), (65, 49), (49, 65), (97, 33), (33, 97), (129, 65), (65, 129))
    systems = ((2, 2), (4, 2), (2, 4), (6, 7), (9, 5), (15, 15), (17, 17),
               (18, 31), (31, 18), (33, 33), (48, 37), (37, 48), (65, 49), (49, 65))
    fact = {(m, n, pad, single, pivoted, dep)
            for m, n in shapes for pad in (0, 3) for single in (False, True)
            for pivoted in (False, True) for dep in ((False, True) if m >= n >= 2 else (False,))}
    fits = {(m, n, pad, single, r, rank)
            for m, n in systems for pad in (0, 3) for single in (False, True)
            for r in (1, 4) for rank in (min(m, n), 3*min(m, n)//4)}
    summary = {"cases": data}
    for group, keys, expected, metrics in (
            ("qr", ("pivoted", "dependent"), fact,
             ("reconstruction", "orthogonality", "formation", "application")),
            ("fits", ("nrhs", "rank"), fits, ("forward", "stationarity"))):
        rows = data[group]
        actual = {(c["m"], c["n"], c["pad"], c["single"], c[keys[0]], c[keys[1]]) for c in rows}
        if len(rows) != len(expected) or actual != expected:
            raise ValueError(f"Incomplete or duplicate {group} grid or unexpected rank")
        stats = summary[group] = {"count": len(rows)}
        for typ, eps in PRECISIONS.items():
            selected = [c for c in rows if c["single"] == (typ == "f32")]
            stats[typ] = {}
            for metric in metrics:
                if not all(0 <= c[metric] <= 50*max(c["m"], c["n"])*eps for c in selected):
                    raise ValueError(f"Out-of-tolerance {group} {typ} {metric}")
                stats[typ][metric] = max(c[metric] for c in selected)
    return summary


def benchmark(exe, time_program, *, upper=False, nrhs=0, lu_op=None, qr=None):
    if lu_op is not None:
        nrhs = 8 if lu_op else 0
    records = []
    for typ, eps in PRECISIONS.items():
        for n in ((64, 128, 256) if qr == "geqp3" else (64, 256, 512)):
            rss = exe.with_suffix(".rss")
            prefix = [time_program, "-f", "%M", "-o", rss] if time_program else []
            extra = ["upper" if upper else "lower", str(nrhs)] if upper or nrhs else []
            if lu_op is not None:
                extra = [str(lu_op)]
            if qr:
                extra = [qr]
            rec = json.loads(run(*prefix, exe, typ, str(n), *extra)[0])
            times = rec["times_ns"]
            if (rec["n"] != n or rec["single"] != (typ == "f32") or len(times) != 11
                    or rec["upper"] != upper or rec["nrhs"] != nrhs
                    or not all(isinstance(t, int) and t > 0 for t in times)
                    or not 0 <= rec["relative_error"] <= 50 * n * eps):
                raise ValueError(f"Bad timing record {rec}")
            quartiles = statistics.quantiles(times, n=4, method="inclusive")
            flops = 2*n*n*nrhs if nrhs else n**3/3
            if lu_op in (0, 3):
                flops = 2*n**3/3 + 2*n*n*nrhs
            routine = LU_ROUTINES[lu_op] if lu_op is not None else ("potrs" if nrhs else "potrf")
            if qr:
                routine, flops = qr, 4*n**3/3  # equivalent QR work, excludes pivot selection
            rec.update(precision=typ, routine=routine, median_ns=statistics.median(times),
                       min_ns=min(times), max_ns=max(times), mean_ns=statistics.mean(times),
                       stdev_ns=statistics.stdev(times), q1_ns=quartiles[0], q3_ns=quartiles[2],
                       warmups=3, samples=len(times), gflops=flops / statistics.median(times))
            if not rec["peak_rss_bytes"]:
                rec["peak_rss_bytes"] = None
            if time_program:
                rec["gnu_peak_rss_kib"] = int(rss.read_text().strip())
            records.append(rec)
    return {"sizes": records}


def libraries(exe, kind):
    system = platform.system()
    if system == "Linux":
        lines = run("ldd", exe)[0].splitlines()
        names = [s.strip() for s in lines if re.match(r"\s*lib(?:lapack|blas|openblas)", s)]
        required = ["libopenblas", "liblapacke"]
    elif system == "Darwin":
        lines = run("otool", "-L", exe)[0].splitlines()[1:]
        names = [s.strip() for s in lines if re.search(r"Accelerate\.framework|lib(?:blas|lapack)", s, re.I)]
        required = ["accelerate.framework"]
    elif system == "Windows":
        lines = run("dumpbin.exe", "/nologo", "/dependents", exe)[0].splitlines()
        names = [s.strip() for s in lines if "openblas.dll" in s.lower()]
        required = ["libopenblas.dll"]
    else:
        return []
    if CI:
        if kind == "portable" and names:
            raise ValueError(f"Unexpected numerical dependency in portable build {names}")
        if kind == "accelerated" and not all(lib in " ".join(names).lower() for lib in required):
            raise ValueError(f"Unexpected numerical linkage {names}, expected {required}")
    return names


def lu_decisions(record):
    # Native kernels may round the two updates differently. Record either decision.
    if set(record) != {"scalar", "panel", "native"} or record["scalar"] != record["panel"]:
        raise ValueError("Panel LU changed the reference pivot decision")
    for provider, pair in record.items():
        if [c["single"] for c in pair] != [True, False]:
            raise ValueError("Missing precision in LU rounding probe")
        for row in pair:
            if (row["first"] not in (1, 65) or row["pivot"] not in (65, 66)
                    or row["info"] not in (0, 66) or not math.isfinite(row["diagonal"])
                    or not math.isfinite(row["multiplier"])):
                raise ValueError(f"Invalid LU probe output for {provider}")
            if provider == "scalar":
                h = 2.0**(-13 if row["single"] else -27)
                if (row["first"], row["pivot"], row["diagonal"], row["multiplier"],
                        row["info"]) != (1, 65, -h*h, -0.5, 0):
                    raise ValueError("Unexpected scalar LU rounding result")
    return record


def lu_panel_result(record):
    summary = lu_result(record["cases"])
    rows = summary["cases"]
    counts = {
        "factors": sum(c["m"]*(c["n"]+c["pad"])-c["pad"] for c in rows),
        "pivots": sum(min(c["m"], c["n"])+1 for c in rows),
        "solutions": sum(c["n"]*(c["nrhs"]+c["pad"])-c["pad"] for c in rows if c["nrhs"]),
    }
    if any(record[k] != v for k, v in counts.items()):
        raise ValueError("Incomplete factor, pivot or solution comparison with scalar LU")
    return {**summary, **counts}


def qr_panel_result(record):
    summary = qr_result({k: record[k] for k in ("qr", "fits")})
    qr, fits = record["qr"], record["fits"]
    # Each strided buffer omits the last row gap. Tau and JPVT have one guard slot.
    counts = {
        "factors": sum(c["m"]*(c["n"]+c["pad"])-c["pad"] for c in qr),
        "tau": sum(min(c["m"], c["n"])+1 for c in qr),
        "pivots": sum(c["n"]+1 for c in qr if c["pivoted"]),
        "solutions": sum(c["n"]*(c["nrhs"]+c["pad"])-c["pad"] for c in fits),
    }
    if any(record.get(k) != v for k, v in counts.items()):
        raise ValueError("Incomplete factor, tau, pivot or solution comparison with scalar QR")
    return {**summary, **counts}


def panel_result(record):
    grid = check_sweep(record["sweep"], True)
    solves = solve_result(record["solves"])
    expected = sum(2*((c["n"]-1)*c["ld"]+c["n"]) for c in grid["cases"])
    if record["compared"] != expected:
        raise ValueError("Incomplete bit comparison with scalar Cholesky")
    return {"compared": expected, "sweep": grid, "solve": solves}


def verify(args, tmp, result):
    selections = ["checks_portable"] if args.portable_only else []
    ntests = PORTABLE_TESTS if args.portable_only else WORKSPACE_TESTS
    result["blood"] = " ".join(run(BLOOD, "--version")).strip()
    if CI and not result["blood"].startswith("blood 0.0.28 "):
        raise ValueError("Expected Blood 0.0.28")
    for step in ("check", "lint"):
        result[step] = " ".join(run(BLOOD, step)).strip()
    result["vm"] = tests(PORTABLE_TESTS, "checks_portable", "--engine", "vm")
    flags = [*selections, "--engine", "native", "--release"]
    result["release"] = tests(ntests, *flags)
    if args.guards or (CI and platform.system() == "Linux"):
        for guard in ("--guard", "--guard=underflow"):
            result[guard[2:]] = tests(ntests, *flags, guard)
    kinds = ["portable"] if args.portable_only else ["portable", "accelerated"]
    for kind in kinds:
        demo = build(tmp, f"examples_{kind}.main", "demo-" + kind)
        example = run(demo)[0]
        if example != "L = [[2.0, 0], [1.0, 3.0]]":
            raise ValueError(f"Unexpected {kind} example output {example!r}")
        entry = "details" if CI else "sweep"
        exe = build(tmp, f"checks_{kind}.{entry}.main", "sweep-" + kind)
        data = {"example": example, "sweep_binary_bytes": exe.stat().st_size}
        result[kind] = data
        if CI or platform.system() == "Linux":
            data["numerical_libraries"] = libraries(exe, kind)
        start = time.monotonic()
        data["sweep"] = sweep_result(exe)
        data["sweep_wall_seconds"] = time.monotonic() - start
        solves = build(tmp, f"checks_{kind}.solve.main", "solve-" + kind)
        if CI or platform.system() == "Linux":
            data["solve_libraries"] = libraries(solves, kind)
        data["solve"] = solve_result(json.loads(run(solves)[0]))
        lu = build(tmp, f"checks_{kind}.lu.main", "lu-" + kind)
        if CI or platform.system() == "Linux":
            data["lu_libraries"] = libraries(lu, kind)
        data["lu"] = lu_result(json.loads(run(lu)[0]))
        qr = build(tmp, f"checks_{kind}.qr.main", "qr-" + kind)
        if CI or platform.system() == "Linux":
            data["qr_libraries"] = libraries(qr, kind)
        data["qr"] = qr_result(json.loads(run(qr)[0]))
        if not CI:
            data["qr"].pop("cases")
            data["solve"].pop("cases")
            data["lu"].pop("cases")
    import svd
    result["svd"] = {}
    svd.exercise(tmp, result["svd"], build, run, libraries if CI or platform.system()=="Linux" else None,
                 portable=args.portable_only, detailed=CI, rounds=int(args.bench or CI),
                 providers=svd.WITH_FAST)
    import eigen
    result["eigen"] = {}
    eigen.exercise(tmp, result["eigen"], build, run, libraries if CI or platform.system() == "Linux" else None,
                   portable=args.portable_only, detailed=CI, rounds=int(args.bench or CI),
                   providers=eigen.WITH_FAST)
    comparison = build(tmp, "checks_portable.eigen_compare.main", "eigen-compare")
    result["eigen_comparison"] = eigen.comparison(json.loads(run(comparison)[0]))
    if CI or platform.system() == "Linux":
        result["eigen_comparison"]["libraries"] = libraries(comparison, "portable")
    import rank
    result["rank"] = {}
    rank.exercise(tmp, result["rank"], build, run, libraries if CI or platform.system() == "Linux" else None,
                  portable=args.portable_only, detailed=CI, rounds=int(args.bench or CI))
    import refine
    result["refine"] = {}
    refine.exercise(tmp, result["refine"], build, run, libraries if CI or platform.system() == "Linux" else None,
                    portable=args.portable_only, detailed=CI, rounds=int(args.bench or CI))
    if CI:
        exact = json.loads(run(sys.executable, ROOT / "tools" / "refine_reference.py")[0])
        if set(exact) != {"portable", "accelerated"} or any(len(v) != 74 for v in exact.values()):
            raise ValueError("Incomplete exact refinement check")
        result["refine_reference"] = exact
    panel = build(tmp, "checks_portable.panel.main", "panel")
    data = result["panel"] = panel_result(json.loads(run(panel)[0]))
    data["binary_bytes"] = panel.stat().st_size
    if CI or platform.system() == "Linux":
        data["libraries"] = libraries(panel, "portable")
    if not CI:
        data["sweep"].pop("cases")
        data["solve"].pop("cases")
    lu_panel = build(tmp, "checks_portable.lu_panel.main", "lu-panel")
    data = result["lu_panel"] = lu_panel_result(json.loads(run(lu_panel)[0]))
    data["binary_bytes"] = lu_panel.stat().st_size
    if CI or platform.system() == "Linux":
        data["libraries"] = libraries(lu_panel, "portable")
    if not CI:
        data.pop("cases")
    if not args.portable_only:
        probe = build(tmp, "checks_accelerated.lu_rounding.main", "lu-rounding")
        result["lu_decisions"] = lu_decisions(json.loads(run(probe)[0]))
    qr_panel = build(tmp, "checks_portable.qr_panel.main", "qr-panel")
    data = result["qr_panel"] = qr_panel_result(json.loads(run(qr_panel)[0]))
    data["binary_bytes"] = qr_panel.stat().st_size
    if CI or platform.system() == "Linux":
        data["libraries"] = libraries(qr_panel, "portable")
    if not CI:
        data.pop("cases")
    if args.browser:
        contract = build(tmp, "checks_portable.main", "contract", True)
        sweep = build(tmp, "checks_portable.sweep.main", "sweep", True)
        lu = build(tmp, "checks_portable.lu.main", "lu", True)
        qr = build(tmp, "checks_portable.qr.main", "qr", True)
        scalar = build(tmp, "checks_portable.svd.main", "svd-scalar", True)
        simd = build(tmp, "checks_portable.svd_simd.main", "svd-simd", True)
        fast = build(tmp, "checks_portable.svd_fast.main", "svd-fast", True)
        eig_ref = build(tmp, "checks_portable.eigen.main", "eigen-scalar", True)
        eig_simd = build(tmp, "checks_portable.eigen_simd.main", "eigen-simd", True)
        eig_fast = build(tmp, "checks_portable.eigen_fast.main", "eigen-fast", True)
        eig_ql = build(tmp, "checks_portable.eigen_ql.main", "eigen-ql", True)
        eig_compare = build(tmp, "checks_portable.eigen_compare.main", "eigen-compare", True)
        rank_ref = build(tmp, "checks_portable.rank.main", "rank-scalar", True)
        rank_simd = build(tmp, "checks_portable.rank_simd.main", "rank-simd", True)
        ref_grid = build(tmp, "checks_portable.refine.main", "refine", True)
        panel_grid = build(tmp, "checks_portable.panel.main", "panel", True)
        lu_panel_grid = build(tmp, "checks_portable.lu_panel.main", "lu-panel", True)
        qr_panel_grid = build(tmp, "checks_portable.qr_panel.main", "qr-panel", True)
        lines = run(sys.executable, ROOT / "tools" / "browser.py", contract, sweep, "--lu", lu,
                    "--qr", qr, "--svd", scalar, simd, "--svd-fast", fast,
                    "--eigen", eig_ref, eig_simd, eig_ql, "--eigen-fast", eig_fast,
                    "--eigen-compare", eig_compare, "--rank", rank_ref, rank_simd, "--refine", ref_grid,
                    "--panel", panel_grid, "--lu-panel", lu_panel_grid, "--qr-panel", qr_panel_grid)[0]
        result["browser"] = [json.loads(line) for line in lines.splitlines()]
    if args.bench or CI:
        for kind in kinds:
            exe = build(tmp, f"checks_{kind}.timing.main", "timing-" + kind)
            timings = result[kind]["timing"] = benchmark(exe, args.gnu_time)
            lu = build(tmp, f"checks_{kind}.lu_timing.main", "lu-timing-" + kind)
            for op in range(len(LU_ROUTINES)):
                timings["sizes"].extend(benchmark(lu, args.gnu_time, lu_op=op)["sizes"])
            qr = build(tmp, f"checks_{kind}.qr_timing.main", "qr-timing-" + kind)
            for routine in QR_ROUTINES:
                timings["sizes"].extend(benchmark(qr, args.gnu_time, qr=routine)["sizes"])
        if len(kinds) == 2:
            for ref, live in zip(*(result[k]["timing"]["sizes"] for k in kinds)):
                live["speedup_vs_portable"] = ref["median_ns"] / live["median_ns"]
        exe = build(tmp, "checks_portable.panel_timing.main", "timing-panel")
        result["panel"]["timing"] = benchmark(exe, args.gnu_time)
        exe = build(tmp, "checks_portable.lu_panel_timing.main", "timing-lu-panel")
        # GETRS uses exactly the same implementation as LuRef.
        timings = benchmark(exe, args.gnu_time, lu_op=0)
        timings["sizes"].extend(benchmark(exe, args.gnu_time, lu_op=3)["sizes"])
        result["lu_panel"]["timing"] = timings
        exe = build(tmp, "checks_portable.qr_panel_timing.main", "timing-qr-panel")
        timings = result["qr_panel"]["timing"] = {"sizes": []}
        for routine in QR_ROUTINES:
            timings["sizes"].extend(benchmark(exe, args.gnu_time, qr=routine)["sizes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable-only", action="store_true", help="skip FFI builds and tests")
    parser.add_argument("--guards", action="store_true", help="run both native heap guards")
    parser.add_argument("--browser", action="store_true", help="requires wasm-ld, Playwright and Chromium")
    parser.add_argument("--bench", action="store_true", help="time lower POTRF, LU, GEQRF, GEQP3, thin SVD, symmetric eigenproblems and SVD solves plus iterative refinement")
    parser.add_argument("--gnu-time", help="path to GNU time for optional Linux peak RSS cross-check")
    parser.add_argument("--ci", action="store_true", help="require the CI backend and record full statistics")
    opts = parser.parse_args()
    CI = opts.ci
    if CI and opts.portable_only:
        parser.error("--ci requires both providers")
    if opts.gnu_time and (not (opts.bench or CI) or platform.system() != "Linux"):
        parser.error("--gnu-time requires --bench on Linux")
    threads = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    for variable in threads:
        os.environ[variable] = "1"
    os.environ["BLOOD_NO_VERDICT_CACHE"] = "1"
    report = {"system": platform.system(), "machine": platform.machine(),
              "threads_requested": {k: os.environ[k] for k in threads}}
    if CI:
        import ci_report
        OUT.mkdir(exist_ok=True)
        (OUT / "commands.log").write_text("", encoding="utf-8")
    started = time.monotonic()
    try:
        if CI:
            report["environment"] = ci_report.environment()
        with tempfile.TemporaryDirectory(prefix="blapack-") as td:
            verify(opts, Path(td), report)
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        if CI:
            ci_report.save(OUT, report)
    if not CI:
        print(json.dumps(report, indent=2, allow_nan=False))
