"""Write one GitHub Actions summary and a complete per-platform evidence bundle."""
import csv
from datetime import datetime, timezone
import json
import os
import platform
from pathlib import Path
import subprocess
import sys


def query(*command):
    try:
        return subprocess.check_output(command, stderr=subprocess.STDOUT, text=True,
                                       errors="replace", timeout=20).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def environment():
    system = platform.system()
    if system == "Darwin":
        cpu = query("sysctl", "-n", "machdep.cpu.brand_string")
        provider = "Accelerate / macOS " + platform.mac_ver()[0]
        sdk = query("xcrun", "--sdk", "macosx", "--show-sdk-version")
    elif system == "Windows":
        cpu = query("pwsh", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor)[0].Name")
        provider = "OpenBLAS 0.3.34 x64 / LAPACKE"
        sdk = os.getenv("WindowsSDKVersion", "unavailable")
    else:
        cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), platform.processor())
        provider = query("dpkg-query", "-W", "liblapacke-dev", "libopenblas-pthread-dev")
        sdk = platform.libc_ver()
    return dict(utc=datetime.now(timezone.utc).isoformat(), cpu=cpu, logical_cpus=os.cpu_count(),
                os_version=platform.platform(), provider=provider, sdk=sdk, python=sys.version.split()[0],
                clang=query(os.getenv("BLOOD_CC", "clang"), "--version").splitlines()[0],
                commit=os.getenv("GITHUB_SHA", "local"), run_id=os.getenv("GITHUB_RUN_ID"),
                attempt=os.getenv("GITHUB_RUN_ATTEMPT"), image=os.getenv("ImageVersion"))


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def mib(v):
    return f"{v / 1048576:.2f}" if v else "n/a"


def routine_label(routine):
    return "GETRSᵀ" if routine == "getrsT" else routine.upper()


def lu_summary(out, md, providers):
    md.extend(["", "### LU accuracy", "",
               "| Build | Routine | Type | Cases | Worst residual | Worst solution error |",
               "|---|---|---|---:|---:|---:|"])
    rows = []
    routines = ("getrf", "getrs", "getrsT", "gesv")
    for label, data in providers.items():
        lu = data.get("lu", {})
        for routine in routines:
            for typ, stats in lu.get(routine, {}).items():
                forward = f"{stats['forward']:.3e}" if "forward" in stats else "—"
                md.append(f"| {label} | {routine_label(routine)} | {typ} | {stats['count']} | "
                          f"{stats['residual']:.3e} | {forward} |")
        for row in lu.get("cases", []):
            eps = 2**-23 if row["single"] else 2**-52
            rows.append(dict(provider=label, routine=routines[row["op"]], **row,
                             tolerance=50*max(row["m"], row["n"])*eps))
    md.extend(["", "GETRF checks the pivoted reconstruction. GETRSᵀ solves the transposed system. "
               "LU tolerances are 50 × max(m, n) × machine epsilon."])
    write_csv(out / "lu.csv", rows)


def qr_summary(out, md, providers):
    md.extend(["", "### QR and least squares", "",
               "| Build | Type | QR | Fits | Reconstruction | Orthogonality | Form Q | Apply Q | "
               "Solution error | Stationarity |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    tables = {"qr": [], "fits": []}
    for label, data in providers.items():
        if "qr" not in data:
            continue
        stats = data["qr"]
        for typ in ("f32", "f64"):
            a, b = stats["qr"][typ], stats["fits"][typ]
            md.append(f"| {label} | {typ} | {stats['qr']['count']//2} | {stats['fits']['count']//2} | "
                      f"{a['reconstruction']:.3e} | {a['orthogonality']:.3e} | {a['formation']:.3e} | "
                      f"{a['application']:.3e} | {b['forward']:.3e} | {b['stationarity']:.3e} |")
        for group, rows in tables.items():
            for c in stats["cases"][group]:
                eps = 2**-23 if c["single"] else 2**-52
                rows.append(dict(provider=label, **c, tolerance=50*max(c["m"], c["n"])*eps))
    for group, rows in tables.items():
        write_csv(out / (group + ".csv"), rows)
    md.extend(["", "Worst relative errors. Each fit also checks numerical rank. "
               "GEQP3 throughput counts the same leading QR work as GEQRF."])


def save(out, result):
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    env = result.get("environment", {})
    title = f"{result['system']} {result['machine']} · {result['status']}"
    md = [f"## {title}", "", f"{result.get('blood', 'Blood')} · {env.get('cpu', '')} · "
          f"{env.get('logical_cpus', '?')} logical CPUs · {result['elapsed_seconds']:.1f} s", "",
          " · ".join(env.get("provider", "").splitlines()).replace("\t", " ") + " · one thread requested", "",
          env.get("clang", ""), "", f"Check and lint — {result.get('check', 'pending')} · "
          f"{result.get('lint', 'pending')}", ""]
    if "error" in result:
        md.extend(["**Failed.** See the job log and the partial measurements in the artifact.", ""])
    md.extend(["| Suite | Passed | Executed | Failed | Skipped | Refused | Wall s |",
               "|---|---:|---:|---:|---:|---:|---:|"])
    for name in ("vm", "release", "guard", "guard=underflow"):
        if name in result:
            r = result[name]
            md.append(f"| {name} | {r['passed']} | {r['executed']} | {r.get('failed',0)} | "
                      f"{r.get('skipped',0)} | {r.get('refused',0)} | {r['wall_seconds']:.2f} |")
    md.extend(["", "### Reconstruction", "",
               "| Provider | Precision | Cases | Median error | Worst error | Most of limit used |",
               "|---|---|---:|---:|---:|---:|"])
    accuracy, timings, samples = [], [], []
    for kind in ("portable", "accelerated"):
        data = result.get(kind, {})
        sweep = data.get("sweep", {})
        cases = sweep.get("cases", [])
        for typ, eps in (("f32", 2**-23), ("f64", 2**-52)):
            if not cases:
                continue
            md.append(f"| {kind} | {typ} | {len(cases)} | {sweep['median_'+typ]:.3e} | "
                      f"{sweep['worst_'+typ]:.3e} | {100*sweep['worst_fraction_'+typ]:.3f}% |")
            for case in cases:
                error = case[typ+"_error"]
                bound = 50 * case["n"] * eps
                accuracy.append(dict(provider=kind, precision=typ, n=case["n"], seed=case["seed"],
                                     ld=case["ld"], triangle="upper" if case["upper"] else "lower",
                                     error=error, tolerance=bound, fraction=error/bound))
    solution_rows = []
    md.extend(["", "### Linear solves", "",
               "| Provider | Precision | Cases | Worst relative residual | Worst relative solution error |",
               "|---|---|---:|---:|---:|"])
    for kind in ("portable", "accelerated"):
        solve = result.get(kind, {}).get("solve", {})
        for typ, eps in (("f32", 2**-23), ("f64", 2**-52)):
            cases = [r for r in solve.get("cases", []) if r["single"] == (typ == "f32")]
            if cases:
                md.append(f"| {kind} | {typ} | {len(cases)} | {solve['worst_residual_'+typ]:.3e} | "
                          f"{solve['worst_forward_'+typ]:.3e} |")
                solution_rows.extend(dict(provider=kind, precision=typ, **r, tolerance=50*r["n"]*eps)
                                     for r in cases)
    write_csv(out / "solves.csv", solution_rows)
    md.extend(["", "Cholesky errors use a limit of 50 × n × machine epsilon."])
    providers = {k: result[k] for k in ("portable", "accelerated") if k in result}
    lu_summary(out, md, providers)
    qr_summary(out, md, providers)
    md.extend(["",
               "### Single-thread benchmark", "",
               "| Routine | Precision | n | Blood ms | Native ms | Speedup | Blood / native peak MiB | "
               "Max Blood allocations / copies across providers |",
               "|---|---|---:|---:|---:|---:|---:|---:|"])
    rows = {k: result.get(k, {}).get("timing", {}).get("sizes", []) for k in ("portable", "accelerated")}
    for kind, records in rows.items():
        for r in records:
            item = {k:v for k,v in r.items() if k not in ("times_ns", "speedup_vs_portable")}
            timings.append(dict(provider=kind, **item, speedup_vs_portable=r.get("speedup_vs_portable", 1)))
            for index, ns in enumerate(r["times_ns"], 1):
                samples.append(dict(provider=kind, routine=r["routine"], precision=r["precision"], n=r["n"], trial=index, ns=ns))
    for a, b in zip(rows["portable"], rows["accelerated"]):
        md.append(f"| {routine_label(a['routine'])} | {a['precision']} | {a['n']} | {a['median_ns']/1e6:.5f} | {b['median_ns']/1e6:.5f} | "
                  f"{b['speedup_vs_portable']:.2f}× | {mib(a['peak_rss_bytes'])} / {mib(b['peak_rss_bytes'])} | "
                  f"{max(a['max_blood_allocs'], b['max_blood_allocs'])} / "
                  f"{max(a['max_buffer_copies'], b['max_buffer_copies'])} |")
    md.extend(["", "LU solves use eight RHS columns. Medians of 11 measurements after 3 warmups. Speedup divides portable time by native time. "
               "Peaks cover the benchmark process through the last timed call. "
               "Blood counters exclude vendor allocations. Timing is informational.", "",
               "The artifact includes JSON, per-case errors, benchmark distributions, raw samples and logs.", ""])
    write_csv(out / "accuracy.csv", accuracy)
    write_csv(out / "timings.csv", timings)
    write_csv(out / "samples.csv", samples)
    text = "\n".join(md)
    (out / "summary.md").write_text(text, encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    print(text)
