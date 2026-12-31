"""Compare a separate 0.11.0 checkout to the two current SIMD providers."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import svd
import verify


def run(old):
    if 'version: "0.11.0"' not in (old / "lapack/package.blood").read_text():
        raise ValueError("Supply a clean 0.11.0 source directory")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    with tempfile.TemporaryDirectory(prefix="svd-baselines-") as td:
        paths = {}
        for name, ws, method in (("previous", old, "simd"), ("simd", ROOT, "simd"), ("fast", ROOT, "fast")):
            verify.ROOT = ws
            entry = "checks_portable.svd_" + method
            path = verify.build(Path(td), entry + ".main", name + "-check")
            data = json.loads(verify.run(path)[0])
            if name == "previous":
                reference = svd.validate(data)["cases"]
            else:
                validate = svd.validate if name == "simd" else svd.validate_fast
                if validate(data)["cases"] != reference:
                    raise ValueError(f"Changed SVD observations in {name}")
            paths[name] = verify.build(Path(td), entry + "_timing.main", name)
        results = []
        names = list(paths)
        for typ, n in (("f32", 128), ("f64", 128), ("f64", 256)):
            records = {name: [] for name in names}
            errors = set()
            for r in range(6):
                i = r % len(names)
                for name in names[i:]+names[:i]:
                    sample = svd.measure(paths[name], verify.run, typ, n, n)
                    records[name].append(sample["times_ns"])
                    errors.add(tuple(sample[k] for k in svd.METRICS[:3]))
            if len(errors) != 1:
                raise ValueError(f"Changed reconstruction or orthogonality in {typ} at {n}")
            medians = {k: statistics.median(map(statistics.median, v)) for k, v in records.items()}
            results.append(dict(precision=typ, n=n, times_ns=records, median_ns=medians,
                                errors=dict(zip(svd.METRICS[:3], errors.pop()))))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    print(json.dumps(run(parser.parse_args().previous.resolve()), allow_nan=False))
