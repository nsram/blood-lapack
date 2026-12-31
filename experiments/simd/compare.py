"""Same-host before/after comparison of public SVD and symmetric QL calls."""
import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile

from ql import ROOT, OLD, eigen, verify
import svd


def compare(tmp, old, name):
    is_svd = name == "svd"
    entry = "checks_portable." + ("svd_fast" if is_svd else "eigen_ql")
    providers = {"previous": (old, entry), "current": (ROOT, entry),
                 "native": (ROOT, "checks_accelerated." + ("svd" if is_svd else "eigen"))}
    paths = {}
    for p, (root, fn) in providers.items():
        verify.ROOT = root
        paths[p] = verify.build(tmp, fn + "_timing.main", name + "-" + p)
    order = list(paths)
    cases = []
    for typ, n in (("f32", 128), ("f64", 64), ("f64", 128), ("f64", 256)):
        times = {p: [] for p in order}
        checks = {}
        # Cover all permutations of three programs.
        for r in range(6):
            names = order if r < 3 else order[::-1]
            i = r % 3
            for p in names[i:] + names[:i]:
                if is_svd:
                    trial = svd.measure(paths[p], verify.run, typ, n, n)
                    metrics = svd.METRICS[:3]
                else:
                    trial = eigen.measure(verify.run, paths[p], typ, n, "vectors")
                    metrics = eigen.METRICS[:4]
                times[p].append(trial["times_ns"])
                key = "native" if p == "native" else "blood"
                stats = {k: trial[k] for k in metrics + ("max_blood_bytes", "max_blood_allocs",
                                                         "max_buffer_copies")}
                if checks.setdefault(key, stats) != stats:
                    raise ValueError(f"Changed errors or heap counters for {name} {p} {typ} {n}")
        medians = {k: statistics.median(map(statistics.median, v)) for k, v in times.items()}
        cases.append(dict(precision=typ, n=n, median_ns=medians, times_ns=times, checks=checks))
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    old = parser.parse_args().previous.resolve()
    if 'version: "0.13.0"' not in (old / "lapack/package.blood").read_text():
        parser.error(f"Use a clean archive of {OLD}")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    with tempfile.TemporaryDirectory(prefix="lapack-compare-") as td:
        result = {job: compare(Path(td), old, job) for job in ("svd", "ql")}
    print(json.dumps(result, allow_nan=False))
