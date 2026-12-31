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
PORTABLE_TESTS = 15
WORKSPACE_TESTS = 44
KERNEL_TESTS = 7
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
    summary = record["summary"] if CI else record
    if summary["factorizations"] != 744:
        raise ValueError(f"Incomplete sweep {summary}")
    for typ in PRECISIONS:
        if not 0 <= summary["worst_fraction_" + typ] <= 1:
            raise ValueError(f"Failed reconstruction {summary}")
    if CI:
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


def benchmark(exe, time_program, *, upper=False, nrhs=0, lu_op=None):
    if lu_op is not None:
        nrhs = 8 if lu_op else 0
    records = []
    for typ, eps in PRECISIONS.items():
        for n in (64, 256, 512):
            rss = exe.with_suffix(".rss")
            prefix = [time_program, "-f", "%M", "-o", rss] if time_program else []
            extra = ["upper" if upper else "lower", str(nrhs)] if upper or nrhs else []
            if lu_op is not None:
                extra = [str(lu_op)]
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
        if not CI:
            data["solve"].pop("cases")
            data["lu"].pop("cases")
    if args.browser:
        contract = build(tmp, "checks_portable.main", "contract", True)
        sweep = build(tmp, "checks_portable.sweep.main", "sweep", True)
        lu = build(tmp, "checks_portable.lu.main", "lu", True)
        lines = run(sys.executable, ROOT / "tools" / "browser.py", contract, sweep, "--lu", lu)[0]
        result["browser"] = [json.loads(line) for line in lines.splitlines()]
    if args.bench or CI:
        for kind in kinds:
            exe = build(tmp, f"checks_{kind}.timing.main", "timing-" + kind)
            timings = result[kind]["timing"] = benchmark(exe, args.gnu_time)
            lu = build(tmp, f"checks_{kind}.lu_timing.main", "lu-timing-" + kind)
            for op in range(len(LU_ROUTINES)):
                timings["sizes"].extend(benchmark(lu, args.gnu_time, lu_op=op)["sizes"])
        if len(kinds) == 2:
            for ref, live in zip(*(result[k]["timing"]["sizes"] for k in kinds)):
                live["speedup_vs_portable"] = ref["median_ns"] / live["median_ns"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable-only", action="store_true", help="skip FFI builds and tests")
    parser.add_argument("--guards", action="store_true", help="run both native heap guards")
    parser.add_argument("--browser", action="store_true", help="requires wasm-ld, Playwright and Chromium")
    parser.add_argument("--bench", action="store_true", help="time lower POTRF and the LU routines")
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
