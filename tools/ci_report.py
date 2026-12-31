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


def svd_summary(out, md, providers):
    if not providers:
        return
    md.extend(["", "### Thin SVD", "",
               "| Build | Type | Cases | Reconstruction | U error | VT error | Spectrum | Projector | Max budget |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    accuracy, scales, timings, samples = [], [], [], []
    by_shape = {}
    for name, data in providers.items():
        stats = data.get("accuracy", {})
        for typ in ("f32", "f64"):
            if typ in stats:
                s = stats[typ]
                md.append(f"| {name} | {typ} | {s['count']} | {s['reconstruction']:.3e} | "
                          f"{s['left']:.3e} | {s['right']:.3e} | {s['spectrum']:.3e} | "
                          f"{s['projector']:.3e} | {100*s['worst_fraction']:.2f}% |")
        if "scales" in stats:
            s = stats["scales"]
            md.append(f"| {name} | f64 range | {s['count']} | {s['reconstruction']:.3e} | "
                      f"{s['left']:.3e} | {s['right']:.3e} | {s['spectrum']:.3e} | "
                      f"— | {100*s['worst_fraction']:.2f}% |")
            for row in stats["cases"]["scales"]:
                scales.append(dict(provider=name, **row, tolerance=50*row["n"]*2**-52))
        for row in stats.get("cases", {}).get("cases", []):
            eps = 2**-23 if row["single"] else 2**-52
            accuracy.append(dict(provider=name, **row, tolerance=50*max(row["m"], row["n"])*eps))
        for rec in data["timings"]:
            key = (rec["precision"], rec["m"], rec["n"])
            by_shape.setdefault(key, {})[name] = rec
            timings.append(dict(provider=name, **{k: v for k, v in rec.items() if k != "times_ns"}))
            for i, ns in enumerate(rec["times_ns"], 1):
                samples.append(dict(provider=name, precision=key[0], m=key[1], n=key[2], trial=i, ns=ns))
    md.extend(["", "Errors are maxima. Projectors compare the repeated leading pair. The range sweep uses 10⁻³⁰⁰ to 10³⁰⁰. "
               "The limit is 50 × max(m, n) × machine epsilon."])
    counts = providers.get("fast", {}).get("accuracy", {}).get("comparison")
    if counts:
        md.extend(["", f"SvdFast matched SvdSimd bit for bit on {counts['matrices']:,} additional matrices. "
                   f"Compared {counts['values']:,} singular value slots, {counts['u']:,} U slots and "
                   f"{counts['vt']:,} VT slots, including guards and padding."])
    names = ("scalar", "simd", "fast", "native")
    complete = [(shape, group) for shape, group in by_shape.items() if all(p in group for p in names)]
    if complete:
        md.extend(["", "| Type | m × n | Scalar ms | SIMD ms | Fast ms | Native ms | Scalar / SIMD | "
                   "SIMD / native | Scalar / fast | SIMD / fast | Fast / native | Peak MiB |",
                   "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for (typ, m, n), group in complete:
            a, b, f, c = (group[p]["median_ns"] / 1e6 for p in names)
            peaks = " / ".join(mib(group[p]["peak_rss_bytes"]) for p in names)
            md.append(f"| {typ} | {m} × {n} | {a:.5f} | {b:.5f} | {f:.5f} | {c:.5f} | "
                      f"{a/b:.2f}× | {b/c:.2f}× | {a/f:.2f}× | {b/f:.2f}× | {f/c:.2f}× | {peaks} |")
        md.extend(["", "Peak RSS follows scalar / SIMD / fast / native order. All Blood paths use f64 scratch. "
                   "Native GESDD uses the requested precision and a different algorithm."])
    write_csv(out / "svd.csv", accuracy)
    write_csv(out / "svd-range.csv", scales)
    write_csv(out / "svd-timings.csv", timings)
    write_csv(out / "svd-samples.csv", samples)


def refine_summary(out, md, providers):
    if not providers:
        return
    from refine import JOBS, MODES, ROUTINES
    md.extend(["", "### Iterative refinement", "",
               "| Provider | Mode | Systems | RHS | Max initial BERR | Max final BERR | Max forward | Max residual | Corrections × RHS | Retries |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    cases, timings, samples, by_job = [], [], [], {}
    for name, data in providers.items():
        stats = data.get("accuracy", {})
        for mode in MODES:
            if mode not in stats:
                continue
            s = stats[mode]
            hist = ", ".join(f"{k}×{v}" for k, v in s["histogram"].items())
            md.append(f"| {name} | {mode} | {s['systems']} | {s['columns']} | {s['initial']:.3e} | "
                      f"{s['final_berr']:.3e} | {s['forward']:.3e} | {s['residual']:.3e} | {hist} | {s['fallbacks']} |")
        for row in stats.get("cases", []):
            for j in range(row["nrhs"]):
                cases.append(dict(provider=name, method=MODES[row["mode"]], routine=ROUTINES[row["op"]],
                                  n=row["n"], nrhs=row["nrhs"], pad=row["pad"], column=j,
                                  initial=row["initial"][j], final_berr=row["final_berr"][j],
                                  steps=row["steps"][j], fallback=row["fallback"],
                                  tolerance=2**(-24 if row["mode"] == 0 else -53),
                                  system_forward=row["forward"], system_residual=row["residual"]))
        for rec in data.get("timings", []):
            key = (name, rec["routine"], rec["n"], rec["nrhs"])
            by_job.setdefault(key, {})[rec["method"]] = rec
            timings.append(dict(provider=name, **{k: v for k, v in rec.items() if k != "times_ns"}))
            for i, ns in enumerate(rec["times_ns"], 1):
                samples.append(dict(provider=name, routine=key[1], n=key[2], nrhs=key[3],
                                    method=rec["method"], trial=i, ns=ns))
    md.extend(["", "BERR is the maximum componentwise backward error per column. Histograms count "
               "correction solves per RHS in the returned pass. Retries count whole systems restarted in f64.",
               "", "| Provider | Routine | n | RHS | Plain f32 µs | Plain f64 µs | Refined f32 µs | Refined f64 µs | Mixed µs | Mixed / plain f64 | Mixed retry |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
    for (name, routine, n, rhs), group in by_job.items():
        if not all(job in group for job in JOBS):
            continue
        cells = " | ".join(f"{group[job]['median_ns']/1000:.2f}" for job in JOBS)
        ratio = group["mixed"]["median_ns"]/group["plain64"]["median_ns"]
        retry = "yes" if group["mixed"]["fallback"] else "no"
        md.append(f"| {name} | {routine} | {n} | {rhs} | {cells} | {ratio:.2f}× | {retry} |")
    md.extend(["", "Both providers run the same Blood refinement loop. Accelerated uses native factors and solves. "
               "All timings include factorization. CSV and JSON include memory, allocation counts, errors and raw timings."])
    write_csv(out / "refine-columns.csv", cases)
    write_csv(out / "refine-timings.csv", timings)
    write_csv(out / "refine-samples.csv", samples)


def rank_summary(out, md, providers):
    if not providers:
        return
    md.extend(["", "### Minimum-norm least squares and pseudoinverses", "",
               "| Build | Type | Solves | Forward | Stationarity | Inverses | APA | PAP | AP symmetry | PA symmetry | P B |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    fits, inverses, timings, samples = [], [], [], []
    by_job = {}
    for name, data in providers.items():
        stats = data.get("accuracy", {})
        for typ, solve in stats.get("fits", {}).items():
            inv = stats.get("pinv", {}).get(typ, {})
            cells = " | ".join(f"{inv[k]:.2e}" if k in inv else "—"
                               for k in ("apa", "pap", "ap_sym", "pa_sym", "solution"))
            md.append(f"| {name} | {typ} | {solve['count']} | {solve['forward']:.2e} | "
                      f"{solve['stationarity']:.2e} | {inv.get('count', 0)} | {cells} |")
        for group, rows in (("fits", fits), ("pinv", inverses)):
            for row in stats.get("cases", {}).get(group, []):
                eps = 2**-23 if row["single"] else 2**-52
                rows.append(dict(provider=name, **row, tolerance=50*max(row["m"], row["n"])*eps))
        for rec in data.get("timings", []):
            key = (rec["precision"], rec["m"], rec["n"], rec["nrhs"], rec["job"])
            by_job.setdefault(key, {})[name] = rec
            timings.append(dict(provider=name, **{k: v for k, v in rec.items() if k != "times_ns"}))
            for i, ns in enumerate(rec["times_ns"], 1):
                samples.append(dict(provider=name, precision=key[0], m=key[1], n=key[2],
                                    nrhs=key[3], job=key[4], trial=i, ns=ns))
    md.extend(["", "All errors are maxima. P denotes the pseudoinverse. GESDD uses Blood for the solve. "
               "Direct GELSD only returns a solution and rank.", "",
               "| Type | Shape | RHS | Job | Scalar µs | SIMD µs | GESDD µs | GELSD µs | Blood heap KiB | Peak MiB |",
               "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"])
    for (typ, m, n, rhs, job), group in by_job.items():
        names = ("scalar", "simd", "gesdd", "gelsd")
        cells = " | ".join(f"{group[p]['median_ns']/1000:.2f}" if p in group else "—" for p in names)
        peaks = " / ".join(mib(group[p]["peak_rss_bytes"]) for p in names if p in group)
        heap = " / ".join(f"{group[p]['max_blood_bytes']/1024:.2f}" for p in names if p in group)
        md.append(f"| {typ} | {m}×{n} | {rhs} | {job} | {cells} | {heap} | {peaks} |")
    md.extend(["", "Solve includes factorization. Reuse times the same Blood application on existing factors. "
               "Memory follows the timings in column order. RSS includes setup and Blood counters exclude vendor allocations."])
    write_csv(out / "rank-fits.csv", fits)
    write_csv(out / "rank-pinv.csv", inverses)
    write_csv(out / "rank-timings.csv", timings)
    write_csv(out / "rank-samples.csv", samples)


def eigen_summary(out, md, providers):
    if not providers:
        return
    md.extend(["", "### Symmetric eigenproblems", "",
               "| Build | Type | Inputs | AQ − QΛ | Reconstruction | Orthogonality | "
               "Spectrum with Q | Values only | Projector | Max budget |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    cases, timings, samples = [], [], []
    by_job = {}
    for name, data in providers.items():
        stats = data.get("accuracy", {})
        for typ in ("f32", "f64"):
            if typ in stats:
                s = stats[typ]
                md.append(f"| {name} | {typ} | {s['count']} | {s['residual']:.3e} | "
                          f"{s['reconstruction']:.3e} | {s['orthogonality']:.3e} | "
                          f"{s['spectrum']:.3e} | {s['values_only']:.3e} | {s['projector']:.3e} | "
                          f"{100*s['worst_fraction']:.2f}% |")
        for row in stats.get("cases", []):
            eps = 2**-23 if row["single"] else 2**-52
            cases.append(dict(provider=name, **row, tolerance=50*row["n"]*eps))
        for rec in data["timings"]:
            key = (rec["precision"], rec["n"], rec["job"])
            by_job.setdefault(key, {})[name] = rec
            timings.append(dict(provider=name, **{k: v for k, v in rec.items() if k != "times_ns"}))
            for i, ns in enumerate(rec["times_ns"], 1):
                samples.append(dict(provider=name, precision=key[0], n=key[1], job=key[2], trial=i, ns=ns))
    md.extend(["", "Each input runs both SYEVD jobs. Errors are maxima with a limit of 50 × n × epsilon. "
               "Projectors check the repeated lowest eigenvalue."])
    counts = providers.get("fast", {}).get("accuracy", {}).get("comparison")
    if counts:
        md.extend(["", f"EigenFast matched EigenSimd bit for bit on {counts['matrices']:,} additional matrices. "
                   f"Compared {counts['values']:,} eigenvalue slots with Q, {counts['values_only']:,} without Q "
                   f"and {counts['vectors']:,} Q slots, including guards and padding."])
    if by_job:
        names = ("scalar", "simd", "fast", "ql", "native")
        md.extend(["", "| Type | n | Job | Scalar ms | SIMD ms | Fast ms | QL ms | Native ms | "
                   "Blood heap KiB | Peak MiB |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
        for (typ, n, job), group in by_job.items():
            times = " | ".join(f"{group[p]['median_ns']/1e6:.5f}" if p in group else "—" for p in names)
            heap = " / ".join(f"{group[p]['max_blood_bytes']/1024:.2f}" if p in group else "—" for p in names)
            peaks = " / ".join(mib(group[p]["peak_rss_bytes"]) if p in group else "—" for p in names)
            md.append(f"| {typ} | {n} | {job} | {times} | {heap} | {peaks} |")
        md.extend(["", "Memory entries follow scalar / SIMD / fast / QL / native order. "
                   "Peak RSS includes setup. Blood heap counters exclude allocations inside the native library.",
                   "", "Each ratio divides median times. Fast and SIMD use Jacobi. QL changes the algorithm.", ""])
        ratios = (("scalar", "simd"), ("simd", "native"), ("scalar", "fast"), ("scalar", "ql"),
                  ("simd", "fast"), ("simd", "ql"), ("fast", "native"), ("ql", "native"))
        md.extend(["| Type | n | Job | Scalar / SIMD | SIMD / native | Scalar / fast | Scalar / QL | "
                   "SIMD / fast | SIMD / QL | Fast / native | QL / native |",
                   "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for (typ, n, job), group in by_job.items():
            cells = " | ".join(f"{group[a]['median_ns']/group[b]['median_ns']:.2f}×"
                               if a in group and b in group else "—" for a, b in ratios)
            md.append(f"| {typ} | {n} | {job} | {cells} |")
    write_csv(out / "eigen.csv", cases)
    write_csv(out / "eigen-timings.csv", timings)
    write_csv(out / "eigen-samples.csv", samples)


def panel_summary(out, md, result):
    data = result["panel"]
    md.extend(["", "### Single-thread panel Cholesky", "",
               f"Matched {data['compared']:,} storage elements bit for bit against scalar Blood, "
               f"including padding. Passed {data['sweep']['factorizations']} reconstruction checks "
               f"and {data['solve']['solves']} solves."])
    write_csv(out / "panel-accuracy.csv", data["sweep"]["cases"])
    write_csv(out / "panel-solves.csv", data["solve"]["cases"])
    if "timing" not in data:
        return
    md.extend(["", "| Type | n | Scalar ms | Panel ms | Native ms | Scalar / panel | Panel / native | Panel heap bytes |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"])
    lookup = {(k, t["precision"], t["n"]): t["median_ns"] for k in ("portable", "accelerated")
              for t in result[k]["timing"]["sizes"] if t["routine"] == "potrf"}
    rows, samples = [], []
    for t in data["timing"]["sizes"]:
        typ, n, median = t["precision"], t["n"], t["median_ns"]
        base = lookup["portable", typ, n]
        native = lookup["accelerated", typ, n]
        rows.append(dict(scalar_ns=base, native_ns=native, speedup=base/median,
                         **{k: v for k, v in t.items() if k != "times_ns"}))
        samples.extend(dict(precision=typ, n=n, sample=i, ns=value)
                       for i, value in enumerate(t["times_ns"], 1))
        md.append(f"| {typ} | {n} | {base/1e6:.4f} | {median/1e6:.4f} | {native/1e6:.4f} | "
                  f"{base/median:.2f}× | {median/native:.2f}× | {t['max_blood_bytes']:,} |")
    write_csv(out / "panel-timings.csv", rows)
    write_csv(out / "panel-samples.csv", samples)


def lu_panel_summary(out, md, result):
    data = result["lu_panel"]
    md.extend(["", "### Single-thread panel LU", "",
               f"Passed {data['observations']} cases. Matched scalar Blood bit for bit on "
               f"{data['factors']:,} factor, {data['pivots']:,} pivot and {data['solutions']:,} "
               "solution slots, including guards. GETRS shares the scalar solve."])
    write_csv(out / "lu-panel-accuracy.csv", data["cases"])
    if "lu_decisions" in result:
        decisions = result["lu_decisions"]
        write_csv(out / "lu-rounding.csv", [dict(provider=k, **row)
                                            for k, rows in decisions.items() for row in rows])
        md.extend(["", "Ill-conditioned 66×66 diagnostic. Each cell shows the pivot row at step 65 "
                   "and the first zero pivot (0 means success). Native choices can vary with rounding.",
                   "", "| Type | Scalar | Panel | Native |", "|---|---:|---:|---:|"])
        for i, typ in enumerate(("f32", "f64")):
            cells = [f"{decisions[k][i]['pivot']} / {decisions[k][i]['info']}"
                     for k in ("scalar", "panel", "native")]
            md.append(f"| {typ} | " + " | ".join(cells) + " |")
    panel_timings(out, md, result, data, "lu-panel")


def qr_panel_summary(out, md, result):
    data = result["qr_panel"]
    md.extend(["", "### Single-thread panel QR", "",
               f"Passed {data['qr']['count']} factorizations and {data['fits']['count']} least-squares fits. "
               f"Matched scalar Blood bit for bit on {data['factors']:,} factor, {data['tau']:,} tau, "
               f"{data['pivots']:,} pivot and {data['solutions']:,} solution slots, including guards."])
    write_csv(out / "qr-panel-accuracy.csv", data["cases"]["qr"])
    write_csv(out / "qr-panel-fits.csv", data["cases"]["fits"])
    panel_timings(out, md, result, data, "qr-panel")


def panel_timings(out, md, result, data, prefix):
    if not data.get("timing", {}).get("sizes"):
        return
    md.extend(["", "| Routine | Type | n | Scalar ms | Panel ms | Native ms | Scalar / panel | "
               "Panel / native | Panel heap bytes |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    lookup = {(k, t["routine"], t["precision"], t["n"]): t["median_ns"]
              for k in ("portable", "accelerated") for t in result[k]["timing"]["sizes"]}
    rows, samples = [], []
    for t in data["timing"]["sizes"]:
        op, typ, n, median = t["routine"], t["precision"], t["n"], t["median_ns"]
        scalar = lookup["portable", op, typ, n]
        native = lookup["accelerated", op, typ, n]
        rows.append(dict(scalar_ns=scalar, native_ns=native, speedup=scalar/median,
                         panel_over_native=median/native, **{k: v for k, v in t.items() if k != "times_ns"}))
        samples.extend(dict(routine=op, precision=typ, n=n, sample=i, ns=value)
                       for i, value in enumerate(t["times_ns"], 1))
        md.append(f"| {op} | {typ} | {n} | {scalar/1e6:.4f} | {median/1e6:.4f} | {native/1e6:.4f} | "
                  f"{scalar/median:.2f}× | {median/native:.2f}× | {t['max_blood_bytes']:,} |")
    write_csv(out / f"{prefix}-timings.csv", rows)
    write_csv(out / f"{prefix}-samples.csv", samples)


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
    svd_summary(out, md, result.get("svd", {}))
    eigen_summary(out, md, result.get("eigen", {}))
    rank_summary(out, md, result.get("rank", {}))
    refine_summary(out, md, result.get("refine", {}))
    if "refine_reference" in result:
        rows = [dict(provider=name, **{k: v for k, v in row.items() if k != "solution_bits"})
                for name, group in result["refine_reference"].items() for row in group]
        write_csv(out / "refine-reference.csv", rows)
        md.extend(["", f"Exact rational checks verified {len(rows)} reported backward errors. "
                   "Forward errors include ill-conditioned examples and are reported separately."])
    if "panel" in result:
        panel_summary(out, md, result)
    if "lu_panel" in result:
        lu_panel_summary(out, md, result)
    if "qr_panel" in result:
        qr_panel_summary(out, md, result)
    if "eigen_comparison" in result:
        comparison = result["eigen_comparison"]
        md.extend(["", f"Scalar and SIMD bit differences on this runner totaled {comparison['mismatches']:,} "
                   f"of {comparison['elements']:,} output elements. This comparison is diagnostic."])
        write_csv(out / "eigen-comparison.csv", comparison["cases"])
    md.extend(["",
               "### Single-thread benchmark", "",
               "| Routine | Precision | n | Blood ms | Native ms | Speedup | Blood / native peak MiB | "
               "Max Blood allocations / copies across providers |",
               "|---|---|---:|---:|---:|---:|---:|---:|"])
    rows = {k: result.get(k, {}).get("timing", {}).get("sizes", []) for k in ("portable", "accelerated")}
    for kind, records in rows.items():
        for r in records:
            item = {k:v for k,v in r.items() if k not in ("times_ns", "speedup_vs_portable")}
            timings.append(dict(provider=kind, **item, speedup_vs_portable=1 if kind == "portable" else r.get("speedup_vs_portable")))
            for index, ns in enumerate(r["times_ns"], 1):
                samples.append(dict(provider=kind, routine=r["routine"], precision=r["precision"], n=r["n"], trial=index, ns=ns))
    for a, b in zip(rows["portable"], rows["accelerated"]):
        md.append(f"| {routine_label(a['routine'])} | {a['precision']} | {a['n']} | {a['median_ns']/1e6:.5f} | {b['median_ns']/1e6:.5f} | "
                  f"{a['median_ns']/b['median_ns']:.2f}× | {mib(a['peak_rss_bytes'])} / {mib(b['peak_rss_bytes'])} | "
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
