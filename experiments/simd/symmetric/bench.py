"""Compare the checked unit-stride kernels with their scalar fallback on the same data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BLOOD = os.getenv("BLOOD", "blood")


def stage(root, dest):
    dest.mkdir()
    for name in ("lapack", "tests", "checks", "examples"):
        shutil.copytree(root / name, dest / name)
    shutil.copy(root / "workspace.blood", dest)


def build(ws, entry, name):
    exe = ws / (name + (".exe" if os.name == "nt" else ""))
    subprocess.run([BLOOD, "build", "checks_portable." + entry + ".main", "--release", "-o", exe],
                   check=True, cwd=ws, stdout=subprocess.DEVNULL)
    return exe


def benchmark(tmp):
    results = []
    for typ in ("f32", "f64"):
        paths = {}
        for kind in ("scalar", "unit"):
            ws = tmp / (typ + kind)
            stage(ROOT, ws)
            if kind == "scalar":
                kernel = ws / "lapack/src/symmetric.blood"
                code = kernel.read_text()
                test = "if incx==1 && incy==1 {"
                if code.count(test) != 4:
                    raise ValueError("Review the unit-stride dispatch")
                kernel.write_text(code.replace(test, "if false {"))
            data = (HERE / "bench.blood").read_text()
            if typ == "f32":
                data = data.replace("f64", "f32").replace("0x7ff8000000001031", "0x7fc01031")
                data = data.replace("dsymv", "ssymv").replace("dsyr2", "ssyr2")
            (ws / "checks/portable/src/symmetric.blood").write_text(data)
            paths[kind] = build(ws, "symmetric", kind)
        for n in (127, 128, 256):
            for op in ("symv", "syr2"):
                for tri in ("lower", "upper"):
                    raw = {kind: [] for kind in paths}
                    for r in range(6):
                        for kind in list(paths)[::1 if r % 2 == 0 else -1]:
                            samples = json.loads(subprocess.check_output([paths[kind], str(n), op, tri]))
                            if len(samples) != 11 or not all(type(t) is int and t > 0 for t in samples):
                                raise ValueError("Invalid timings")
                            raw[kind].append(samples)
                    med = {k: statistics.median(map(statistics.median, groups)) for k, groups in raw.items()}
                    results.append(dict(precision=typ, n=n, operation=op, triangle=tri, median_ns=med,
                                        scalar_over_unit=med["scalar"]/med["unit"], samples_ns=raw))
    return results


def compare(tmp, previous):
    # Append all raw output slots (including guards) to the established QL grid.
    for index, root in enumerate((previous, ROOT)):
        ws = tmp / ("grid" + str(index))
        stage(root, ws)
        source = ws / "tests/shared/src/eigen_grid.blood"
        data = source.read_text().replace("projector: f64,", "projector: f64, bits: Vec<u64>,")
        for cast in (".to_u64()", ""):
            data = data.replace("    EigenObservation { n,family", f"""    let bits: Vec<u64> = []
    for value in w {{ bits.push(value.to_bits(){cast}) }}
    for value in v {{ bits.push(value.to_bits(){cast}) }}
    for value in q {{ bits.push(value.to_bits(){cast}) }}
    EigenObservation {{ bits: move bits,n,family""", 1)
        source.write_text(data)
        output = subprocess.check_output([build(ws, "eigen_ql", "grid")])
        if index == 0:
            original = output
        elif output != original:
            raise ValueError("QL observations or output bits changed")
    rows = json.loads(output)
    if len(rows) != 1152 or sum(len(r["bits"]) for r in rows) != 1104000:
        raise ValueError("Incomplete QL comparison")
    return dict(matrices=1152, slots=1104000, sha256=hashlib.sha256(output).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, help="also compare QL with a clean 0.13.0 directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        result = dict(blood=subprocess.check_output([BLOOD, "--version"], text=True).strip(),
                      rounds=6, warmups=3, samples=11, results=benchmark(tmp))
        if args.previous:
            result["ql"] = compare(tmp, args.previous.resolve())
        print(json.dumps(result, allow_nan=False))
