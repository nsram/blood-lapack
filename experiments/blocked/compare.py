"""Opt-in comparison. The normal workspace and CI never fetch an experimental package."""
import argparse
import base64
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import verify
import ci_report

# The same compiler and stdlib build both snapshots. Only the three pure
# pkg/blas files below are copied to each throwaway workspace.
VERSIONS = {
    "release": ("c3b7430d145ebedb7248e0b92a86780d14c8c211",
                "577d84af63fba92640929cc21c9b1e91ff4d5a5a6c8a7eb3a6058d32f15d0f76",
                "8ba22b2dd2f5c30f3670d0385a168e6e074dbb23e905937f270e308b7bdb4e0f"),
    "upstream": ("83a3253396092ecf9540ce71c9060b8f1b73ec12",
                 "5a774358d8c222e7d00e4c8aeb4dc7bfa2231544b160d51efdd2e737f911b8cf",
                 "f723333405c396dd39cf91470b299ebc12872ef503a5d2961bfcb24d8ac0905b"),
}
MANIFEST = "31cd08e9e84c9e2f1c5368b1fa1bf124bcf6dba107f3f8575302d2f8bceb89d9"
BLOCKED_TESTS = 29


def stage(ws, name, local):
    sha, api, kernel = VERSIONS[name]
    (ws / "blas").mkdir(parents=True)
    for filename, digest in [("package.blood", MANIFEST), ("blas.blood", api), ("ref.blood", kernel)]:
        if local:
            data = (local / filename).read_bytes().replace(b"\r\n", b"\n")
        else:
            url = f"https://raw.githubusercontent.com/anomalyco/blood/{sha}/pkg/blas/{filename}"
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=40) as response:
                        data = response.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(1 << attempt)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Wrong {name} BLAS bytes for {filename}")
        (ws / "blas" / filename).write_bytes(data)
    for source, member in [(ROOT / "lapack", "lapack"), (ROOT / "tests/shared", "shared"),
                           (HERE, "blocked"), (HERE / "checks", "checks")]:
        shutil.copytree(source / "src", ws / member / "src")
        shutil.copyfile(source / "package.blood", ws / member / "package.blood")
    (ws / "workspace.blood").write_text(
        'Workspace {\n    members: ["lapack", "shared", "blas", "blocked", "checks"]\n'
        '    toolchain: "0.0.28"\n}\n', encoding="utf-8")


def browser_sweep(tmp, name):
    # Optional. Use the same WASI host and assertions as the root browser check.
    import browser
    wasm = verify.build(tmp, "checks_blocked.sweep.main", name + "-sweep", wasm=True)
    solve = verify.build(tmp, "checks_blocked.solve.main", name + "-solve", wasm=True)
    lu = verify.build(tmp, "checks_blocked.lu.main", name + "-lu", wasm=True)
    qr = verify.build(tmp, "checks_blocked.qr.main", name + "-qr", wasm=True)
    output = io.StringIO()
    with browser.sync_playwright() as pw:
        chromium = pw.chromium.launch(headless=True, executable_path=os.getenv("CHROMIUM_BIN"))
        try:
            with redirect_stdout(output):
                browser.run(chromium, wasm, True)
            page = chromium.new_page()
            rows = page.evaluate(browser.JS, {"sweep": True,
                                 "binary": base64.b64encode(solve.read_bytes()).decode()})
            checked = verify.solve_result(rows)
            checked.pop("cases")
            data = page.evaluate(browser.JS, {"sweep": True,
                                 "binary": base64.b64encode(lu.read_bytes()).decode()})
            lu_checked = verify.lu_result(data)
            lu_checked.pop("cases")
            data = page.evaluate(browser.JS, {"sweep": True,
                                 "binary": base64.b64encode(qr.read_bytes()).decode()})
            qr_checked = verify.qr_result(data)
            qr_checked.pop("cases")
        finally:
            chromium.close()
    return {**json.loads(output.getvalue()), "solve": checked, "solve_bytes": solve.stat().st_size,
            "lu": lu_checked, "lu_bytes": lu.stat().st_size,
            "qr": qr_checked, "qr_bytes": qr.stat().st_size}


def build_and_check(tmp, name, opts):
    blocked = name in VERSIONS
    target = "checks_blocked" if blocked else "checks_" + name
    verify.ROOT = ROOT
    stats = {}
    if blocked:
        verify.ROOT = tmp / ("ws-" + name)
        stage(verify.ROOT, name, getattr(opts, name + "_dir"))
        stats["blas_commit"] = VERSIONS[name][0]
        for step in ("check", "lint"):
            stats[step] = " ".join(verify.run(verify.BLOOD, step)).strip()
        stats["native_tests"] = verify.tests(BLOCKED_TESTS, target, "--engine", "native", "--release")
        if opts.vm:
            stats["vm_tests"] = verify.tests(BLOCKED_TESTS, target, "--engine", "vm")
        if opts.guards:
            for flag in ("--guard", "--guard=underflow"):
                stats[flag] = verify.tests(BLOCKED_TESTS, target, "--engine", "native", "--release", flag)
        if opts.browser:
            stats["browser"] = browser_sweep(tmp, name)
    exe = verify.build(tmp, target + ".details.main", name + "-details")
    sweep = verify.sweep_result(exe)  # applies the repository's full grid and tolerance checks
    cases = sweep.pop("cases")
    stats["sweep"] = sweep
    solve = verify.build(tmp, target + ".solve.main", name + "-solve")
    stats["solve"] = verify.solve_result(json.loads(verify.run(solve)[0]))
    lu = verify.build(tmp, target + ".lu.main", name + "-lu")
    stats["lu"] = verify.lu_result(json.loads(verify.run(lu)[0]))
    qr = verify.build(tmp, target + ".qr.main", name + "-qr")
    stats["qr"] = verify.qr_result(json.loads(verify.run(qr)[0]))
    if not opts.cases:
        stats["qr"].pop("cases")
        stats["solve"].pop("cases")
        stats["lu"].pop("cases")
    qr_bench = verify.build(tmp, target + ".qr_timing.main", name + "-qr-timing")
    stats["qr_timing_exe_bytes"] = qr_bench.stat().st_size
    lu_bench = verify.build(tmp, target + ".lu_timing.main", name + "-lu-timing")
    stats["lu_timing_exe_bytes"] = lu_bench.stat().st_size
    bench = verify.build(tmp, target + ".timing.main", name + "-timing")
    stats["timing_exe_bytes"] = bench.stat().st_size
    kind = "accelerated" if name == "accelerated" else "portable"
    if platform.system() != "Windows" or shutil.which("dumpbin.exe"):
        verify.libraries(exe, kind)
        verify.libraries(solve, kind)
        verify.libraries(qr, kind)
        verify.libraries(qr_bench, kind)
        verify.libraries(lu, kind)
        verify.libraries(lu_bench, kind)
        libs = verify.libraries(bench, kind)
        stats["libraries"] = [line.split()[0] for line in libs]
    if platform.machine() in ("x86_64", "AMD64") and shutil.which("objdump"):
        # Static instruction counts across the executable. No runtime inference.
        dump = subprocess.run(["objdump", "-d", bench], capture_output=True)
        if not dump.returncode:
            stats["packed_opcodes"] = {
                op: len(re.findall(rb"\b" + op.encode() + rb"\b", dump.stdout))
                for op in ("vmulps", "vmulpd", "vaddps", "vaddpd")
            }
    return stats, bench, lu_bench, qr_bench, cases


def compare(tmp, opts, report):
    verify.CI = True  # keep the same sweep validation as GitHub Actions
    verify.OUT = opts.out.parent
    verify.ROOT = ROOT
    version = " ".join(verify.run(verify.BLOOD, "--version")).strip()
    if not version.startswith("blood 0.0.28 "):
        raise RuntimeError(f"Expected Blood 0.0.28, got {version}")
    info = ci_report.environment()
    if not os.getenv("GITHUB_SHA"):
        info["commit"] = ci_report.query("git", "-C", str(ROOT), "rev-parse", "HEAD")
    if hasattr(os, "sched_getaffinity"):
        info["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    report.update(blood=version, environment=info, threads_requested=1,
                  rounds=opts.rounds, providers={}, process_order=[])
    if not opts.no_native:
        report["base_tests"] = verify.tests(verify.WORKSPACE_TESTS, "--engine", "native", "--release")
    else:
        report["base_tests"] = verify.tests(verify.PORTABLE_TESTS, "checks_portable", "--engine", "native", "--release")
    if opts.vm:
        report["kernel_vm"] = verify.tests(verify.KERNEL_TESTS, "-k", "lapack.kernels.", "--engine", "vm")
    names = ["portable", "release", "upstream"]
    if not opts.no_native:
        names.append("accelerated")
    binaries, lu_binaries, qr_binaries = {}, {}, {}
    for name in names:
        data, binary, lu_binaries[name], qr_binaries[name], cases = build_and_check(tmp, name, opts)
        report["providers"][name] = data
        binaries[name] = binary
        if opts.cases:
            data["sweep"]["cases"] = cases
        data["timings"] = {}
    verify.ROOT = ROOT
    # Rotate position each round. All executables have finished building.
    # The existing timer launches in its own process per precision and size.
    for r in range(opts.rounds):
        order = names[r % len(names):] + names[:r % len(names)]
        report["process_order"].append(order)
        for name in order:
            table = report["providers"][name]["timings"]
            for side in ("lower", "upper"):
                for nrhs in (0, 1, 8):
                    records = verify.benchmark(binaries[name], None, upper=side == "upper", nrhs=nrhs)
                    routine = "potrf" if not nrhs else f"potrs{nrhs}"
                    for m in records["sizes"]:
                        key = f"{routine}-{side}-{m['precision']}-{m['n']}"
                        table.setdefault(key, []).append(m)
            for op, routine in enumerate(verify.LU_ROUTINES):
                records = verify.benchmark(lu_binaries[name], None, lu_op=op)
                for m in records["sizes"]:
                    key = f"{routine}-full-{m['precision']}-{m['n']}"
                    table.setdefault(key, []).append(m)
            for routine in verify.QR_ROUTINES:
                records = verify.benchmark(qr_binaries[name], None, qr=routine)
                for m in records["sizes"]:
                    key = f"{routine}-full-{m['precision']}-{m['n']}"
                    table.setdefault(key, []).append(m)
    summary = {}
    for key in report["providers"]["portable"]["timings"]:
        row = {}
        for name, data in report["providers"].items():
            runs = data["timings"][key]
            series = [r["median_ns"] for r in runs]
            row[name] = {"median_ns": statistics.median(series),
                         "min_median_ns": min(series), "max_median_ns": max(series),
                         "max_heap_bytes": max(r["max_blood_bytes"] for r in runs),
                         "peak_rss_bytes": max((r["peak_rss_bytes"] or 0) for r in runs) or None,
                         "max_allocs": max(r["max_blood_allocs"] for r in runs),
                         "max_copies": max(r["max_buffer_copies"] for r in runs),
                         "max_relative_error": max(r["relative_error"] for r in runs)}
            row[name]["speedup_vs_ref"] = row["portable"]["median_ns"] / row[name]["median_ns"]
        summary[key] = row
    report["summary"] = summary
    print("Median milliseconds per validated call")
    print("case", *names, "upstream speedup vs Ref")
    for key, row in summary.items():
        print(key, *(f"{v['median_ns']/1e6:.5f}" for v in row.values()),
              f"{row['upstream']['speedup_vs_ref']:.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, help="offline v0.0.28 pkg/blas folder")
    parser.add_argument("--upstream-dir", type=Path, help="offline pinned upstream pkg/blas folder")
    parser.add_argument("--no-native", action="store_true", help="skip vendor library comparison")
    parser.add_argument("--guards", action="store_true", help="repeat prototype tests with both heap guards")
    parser.add_argument("--vm", action="store_true", help="also run prototype tests with the Blood VM")
    parser.add_argument("--browser", action="store_true", help="also run both Wasm sweeps in Chromium")
    parser.add_argument("--ci", action="store_true", help="write summaries, per-case CSV and sample files")
    parser.add_argument("--cases", action="store_true", help="retain all sweep observations")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "ci-results" / "blocked" / "results.json")
    opts = parser.parse_args()
    if opts.rounds < 1:
        parser.error("use at least one round")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    os.environ["BLOOD_NO_VERDICT_CACHE"] = "1"
    start = time.monotonic()
    if opts.ci:
        if opts.no_native:
            parser.error("--ci requires the native comparison")
        opts.cases = True
        opts.vm = True
        opts.guards = opts.guards or platform.system() == "Linux"
    opts.out = opts.out.resolve()
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    (opts.out.parent / "commands.log").write_text("", encoding="utf-8")
    results = {"status": "failed"}
    try:
        with tempfile.TemporaryDirectory(prefix="chol-") as td:
            compare(Path(td), opts, results)
        results["status"] = "passed"
    except Exception as exc:
        results["error"] = str(exc)
        raise
    finally:
        results["elapsed_seconds"] = time.monotonic() - start
        opts.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if opts.ci:
            import report
            report.publish(opts.out.parent, results)
    print(f"Saved {opts.out}")
