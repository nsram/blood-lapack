"""Measure the GEQP3 screening overhead when all remaining columns have equal norms."""
import json
from pathlib import Path
import shutil
import statistics
import tempfile

from measure import ROOT, ENTRY, build, measure, replace_once


def run(ws):
    for directory in ("lapack", "checks", "tests", "examples"):
        shutil.copytree(ROOT / directory, ws / directory)
    shutil.copyfile(ROOT / "workspace.blood", ws / "workspace.blood")
    timing = ws / "tests/shared/src/qr_timing.blood"
    timing.write_text(replace_once(timing.read_text(encoding="utf-8"),
                                   "let input = qr_design(n,n,false)",
                                   "let input = Vec.filled<f64>(n*n,0.0)\n"
                                   "    for i in 0..n { input[i*n+i] = 1.0 }"), encoding="utf-8")
    exes = {"scalar": build(ws, "scalar", "checks_portable.qr_timing.main", ws),
            "panel": build(ws, "panel", ENTRY, ws)}
    src = ws / "lapack/src/qr_ordered.blood"
    src.write_text(replace_once(src.read_text(encoding="utf-8"), "QR_SCREEN_ROWS: u64 = 65536",
                                "QR_SCREEN_ROWS: u64 = 0"), encoding="utf-8")
    exes["full"] = build(ws, "full", ENTRY, ws)
    names = list(exes)
    result = dict(matrix="identity", n=256, routine="geqp3", precision="f64", rounds=6)
    samples = {k: [] for k in names}
    for i in range(result["rounds"]):
        pos = i % len(names)
        for name in names[pos:] + names[:pos]:
            row = measure(exes[name], "f64", result["n"], "geqp3")
            if row["relative_error"] != 0:
                raise ValueError("Identity factorization changed")
            samples[name].append(row["times_ns"])
    result["times_ns"] = samples
    result["median_ns"] = {k: statistics.median(map(statistics.median, rows))
                           for k, rows in samples.items()}
    return result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="qr-tie-") as folder:
        print(json.dumps(run(Path(folder)), allow_nan=False))
