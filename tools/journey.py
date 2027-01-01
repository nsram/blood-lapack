"""Extract six f64 comparisons from one or more successful verify.py --ci reports."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys


# Job, square order, Blood provider, report section, optional timing group.
JOBS = (
    ("POTRF lower", 512, "Panel", "panel", None),
    ("GETRF", 512, "LuPanel", "lu_panel", None),
    ("GEQRF", 512, "QrPanel", "qr_panel", None),
    ("GEQP3", 256, "QrPanel", "qr_panel", None),
    ("GESDD thin, U and Vᵀ", 128, "SvdFast", "svd", "fast"),
    ("SYEVD with vectors", 128, "EigenQl", "eigen", "ql"),
)


def samples(records, job, n):
    def matches(r):
        if r["precision"] != "f64" or r["single"] is not False or r["n"] != n:
            return False
        if job.startswith("GESDD"):
            # The thin SVD benchmark always computes both sets of vectors.
            return r["m"] == n and r["left"] is not None and r["right"] is not None
        if job.startswith("SYEVD"):
            return r["job"] == "vectors" and r["vectors"] is True
        return r["routine"] == job.split()[0].lower() and r["upper"] is False and r["nrhs"] == 0

    rows = [r for r in records if matches(r)]
    if len(rows) != 1:
        raise ValueError(f"expected one f64 {job} at n={n}, found {len(rows)}")
    row, = rows
    times = row["times_ns"]
    if (row["warmups"] != 3 or row["samples"] != 11 or not isinstance(times, list)
            or len(times) != 11 or not all(type(t) is int and t > 0 for t in times)):
        raise ValueError(f"invalid or incomplete samples for {job}")
    return times


def backend(data):
    # Only name a library if the recorded linkage agrees across workloads.
    links = [data["accelerated"].get(k, []) for k in ("numerical_libraries", "lu_libraries", "qr_libraries")]
    links.extend(data[k]["native"].get("timing_libraries", []) for k in ("svd", "eigen"))
    names = [" ".join(group).lower() for group in links]
    if all("libopenblas" in name for name in names):
        return "OpenBLAS"
    if all("accelerate.framework" in name for name in names):
        return "Accelerate"
    return "Native"


def extract(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    if data["status"] != "passed":
        raise ValueError("run did not pass")
    system = data["system"]
    suites = ("vm", "release", "guard", "guard=underflow") if system == "Linux" else ("vm", "release")
    for suite in suites:
        t = data[suite]
        if (t["passed"] != t["executed"] or t["passed"] <= 0
                or any(t[k] for k in ("failed", "skipped", "refused"))):
            raise ValueError(f"incomplete {suite} suite")
    threads = data["threads_requested"]
    if any(threads[k] != "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")):
        raise ValueError("expected one requested thread")

    # Whitelist public identifiers. Never copy the environment or linker output.
    platform = {"Linux": "Linux x64", "Windows": "Windows x64", "Darwin": "macOS arm64"}[system]
    arches = ("arm64", "aarch64") if system == "Darwin" else ("x86_64", "amd64")
    if data["machine"].lower() not in arches:
        raise ValueError("unexpected runner architecture")
    env = data["environment"]
    commit = env["commit"]
    version = re.match(r"blood (\d+\.\d+\.\d+)", data["blood"])
    if not version or not re.fullmatch(r"[a-f0-9]{40}|local", commit):
        raise ValueError("invalid compiler version or commit")
    result = dict(platform=platform, native=backend(data), blood=version[1], commit=commit,
                  sha256=hashlib.sha256(raw).hexdigest(), precision="f64", threads_requested=1,
                  warmups=3, samples_per_provider=11, rows=[])
    for job, n, provider, section, group in JOBS:
        if group:
            blood = data[section][group]["timings"]
            vendor = data[section]["native"]["timings"]
        else:
            blood = data[section]["timing"]["sizes"]
            vendor = data["accelerated"]["timing"]["sizes"]
        a, b = samples(blood, job, n), samples(vendor, job, n)
        am, bm = median(a), median(b)
        result["rows"].append(dict(job=job, n=n, provider=provider, blood_ns=a, native_ns=b,
                                   blood_median_ns=am, native_median_ns=bm, blood_over_native=am / bm))
    return result


def markdown(run):
    lines = [
        f"### {run['platform']} · {run['native']} · Blood {run['blood']} · `{run['commit'][:10]}`",
        "", "f64 medians from 11 calls per provider after 3 warmups. One thread requested. "
        "Ratios above 1 mean native was faster.", "",
        "| Job | n | Provider | Blood ms | Native ms | Blood / native |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for row in run["rows"]:
        lines.append(f"| {row['job']} | {row['n']} | {row['provider']} | "
                     f"{row['blood_median_ns']/1e6:.3f} | {row['native_median_ns']/1e6:.3f} | "
                     f"{row['blood_over_native']:.2f}× |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, metavar="results.json")
    parser.add_argument("--json", action="store_true", help="emit provenance and raw nanosecond samples")
    args = parser.parse_args()
    runs = []
    for i, path in enumerate(args.reports, 1):
        try:
            runs.append(extract(path))
        except KeyError as exc:
            parser.error(f"report {i}: missing field or unsupported platform {exc}")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            parser.error(f"report {i}: {exc}")
    print(json.dumps(runs, indent=2) if args.json else "\n\n".join(map(markdown, runs)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
