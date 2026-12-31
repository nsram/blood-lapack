"""Job summary and row-oriented evidence for the optional Cholesky, LU and QR experiment."""
import os
import platform

from ci_report import lu_summary, mib, qr_summary, routine_label, write_csv


def publish(out, results):
    env = results.get("environment", {})
    names = list(results.get("providers", {}))
    lines = [f"## Cholesky, LU and QR experiment · {platform.system()} {platform.machine()} · {results['status']}", "",
             f"{results.get('blood', 'Blood')} · {env.get('cpu', '')} · "
             f"{env.get('logical_cpus', '?')} logical CPUs · {results['elapsed_seconds']:.1f} s", "",
             f"{env.get('clang', '')} · " + " ".join(env.get("provider", "").split())
             + " · one thread requested", ""]
    if results["status"] != "passed":
        lines.extend(["**Failed.** The job log and partial results identify the last step.", ""])
    for field, label in (("base_tests", "Workspace release tests"), ("kernel_vm", "Kernel VM tests")):
        if field in results:
            result = results[field]
            lines.append(f"{label} {result['passed']}/{result['executed']} in {result['wall_seconds']:.2f} s")
            lines.append("")
    lines.extend(["| Build | BLAS revision | Native tests | VM | Guard | Underflow | POTRF | POTRS |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    accuracy, solves, times, samples, providers = [], [], [], [], []
    for label, data in results.get("providers", {}).items():
        counts = []
        for field in ("native_tests", "vm_tests", "--guard", "--guard=underflow"):
            rec = data.get(field)
            counts.append(f"{rec['passed']}/{rec['executed']}" if rec else "—")
        lines.append(f"| {label} | {data.get('blas_commit','—')[:10]} | " + " | ".join(counts)
                     + f" | {data['sweep']['factorizations']} | {data['solve']['solves']} |")
        for record in data["sweep"]["cases"]:
            for prec, eps in (("f32", 2**-23), ("f64", 2**-52)):
                accuracy.append(dict(build=label, precision=prec, n=record["n"], seed=record["seed"],
                                     ld=record["ld"], upper=record["upper"], error=record[prec + "_error"],
                                     tolerance=50*record["n"]*eps))
        for rec in data["solve"]["cases"]:
            eps = 2**-23 if rec["single"] else 2**-52
            solves.append(dict(build=label, **rec, tolerance=50*rec["n"]*eps))
        for key, group in data["timings"].items():
            for index, trial in enumerate(group, 1):
                times.append(dict(build=label, case=key, round=index,
                                  **{k: v for k, v in trial.items() if k != "times_ns"}))
                samples.extend(dict(build=label, case=key, round=index, sample=i, ns=ns)
                               for i, ns in enumerate(trial["times_ns"], 1))
        if data["timings"]:
            flat = [trial for runs in data["timings"].values() for trial in runs]
            providers.append((label, mib(max((m["peak_rss_bytes"] or 0) for m in flat) or None),
                              max(m["max_blood_allocs"] for m in flat),
                              max(m["max_blood_bytes"] for m in flat),
                              max(m["max_buffer_copies"] for m in flat)))
    lines.extend(["", "### Worst Cholesky relative errors", "",
                  "| Build | Type | Reconstruction | Solve residual | Solution error |",
                  "|---|---|---:|---:|---:|"])
    for label, data in results.get("providers", {}).items():
        for typ in ("f32", "f64"):
            lines.append(f"| {label} | {typ} | {data['sweep']['worst_'+typ]:.3e} | "
                         f"{data['solve']['worst_residual_'+typ]:.3e} | "
                         f"{data['solve']['worst_forward_'+typ]:.3e} |")
    lu_summary(out, lines, results.get("providers", {}))
    qr_summary(out, lines, results.get("providers", {}))
    if results.get("summary"):
        lines.extend(["", "### Median milliseconds", "",
                      "| Routine | Layout | Type | n | " + " | ".join(names)
                      + " | Scalar / upstream | Upstream / native |",
                      "|---|---|---|---:|" + "---:|" * (len(names)+2)])
        for key, row in results["summary"].items():
            routine, side, typ, n = key.split("-")
            values = " | ".join(f"{row[name]['median_ns']/1e6:.5f}" for name in names)
            ratio = row["upstream"]["median_ns"]/row["accelerated"]["median_ns"]
            routine = routine_label(routine.replace("potrs", "POTRS × "))
            lines.append(f"| {routine} | {side} | {typ} | {n} | {values} | "
                         f"{row['upstream']['speedup_vs_ref']:.2f}× | {ratio:.2f}× |")
        lines.extend(["", f"{results['rounds']} rotating rounds. Each process measures 11 calls "
                      "after three warmups. POTRS and GETRS reuse the factor. LU solves use eight RHS columns. "
                      "Timings are informational.", "",
                      "| Build | Peak MiB | Allocations | Blood bytes | Buffer copies |",
                      "|---|---:|---:|---:|---:|"])
        for name, peak, allocations, size, copies in providers:
            lines.append(f"| {name} | {peak} | {allocations} | {size} | {copies} |")
        lines.extend(["", "Maxima across cases. Process peaks include setup and loaded libraries. "
                      "Blood counters exclude vendor allocations. See the artifact for per-case data."])
    for filename, rows in (("accuracy", accuracy), ("solves", solves), ("timings", times),
                           ("samples", samples)):
        write_csv(out / (filename + ".csv"), rows)
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(text)
    print(text)
