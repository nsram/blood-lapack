"""Compare QR kernels and two single-change controls with one thread per process."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "experiments/blocked"), str(ROOT / "experiments/scaling")]
import verify
from attribute import build
from compare import VERSIONS, stage

ENTRY = "checks_portable.qr_panel_timing.main"


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"Unexpected control source near {old}")
    return code.replace(old, new)


def inner_check(code):
    # Keep the same row slices and the final finite check. Add back just the
    # inner check and its early exit, so we can inspect the generated loop.
    for p, typ, expr in [("s", "f32", "(row[k].to_f64()-v*w[k]).to_f32()"),
                         ("d", "f64", "row[k]-v*w[k]")]:
        code = replace_once(code, f"    for k in 0..row.len() {{ row[k] = {expr} }}",
                            f"""    for k in 0..row.len() {{
        let value = {expr}
        if !value.is_finite() {{ fail lapack.Error.ArithmeticFailure }}
        row[k] = value
    }}""")
        for signature in [f"priv fn {p}subtract(mut row: [{typ}],v: f64,w: [f64])",
                          f"priv fn {p}rows(m: u64,j: u64,stop: u64,mut a: [{typ}],ld: u64,tau: {typ},mut w: [f64])"]:
            code = replace_once(code, signature+" {", signature+" fails { lapack.Error } {")
        for call in [f"{p}subtract(mut a[at+1..at+1+cols],v,w[0..cols])",
                     f"{p}rows(m,j,n,mut a,ld,h,mut w)"]:
            if code.count(call) != (1 if "subtract" in call else 2):
                raise ValueError(f"Unexpected calls to {call}")
            code = code.replace(call, call+"?")
    return code


def programs(tmp, args):
    exes = {"scalar": build(tmp, "scalar", "checks_portable.qr_timing.main", ROOT),
            "native": build(tmp, "native", "checks_accelerated.qr_timing.main", ROOT),
            "panel": build(tmp, "panel", ENTRY, ROOT)}
    for variant in VERSIONS:
        ws = tmp / ("ws-" + variant)
        stage(ws, variant, getattr(args, variant))
        exes[variant] = build(tmp, variant, "checks_blocked.qr_timing.main", ws)
    ws = tmp / "controls"
    ws.mkdir()
    for directory in ("lapack", "checks", "tests", "examples"):
        shutil.copytree(ROOT / directory, ws / directory)
    shutil.copyfile(ROOT / "workspace.blood", ws / "workspace.blood")
    path = ws / "lapack/src/qr_ordered.blood"
    src = path.read_text(encoding="utf-8")
    path.write_text(inner_check(src), encoding="utf-8")
    exes["inner"] = build(tmp, "inner", ENTRY, ws)
    if args.ir:
        for label, root in (("panel", ROOT), ("inner", ws)):
            subprocess.run([verify.BLOOD, "build", ENTRY, "--release", "--emit", "ir", "-o",
                            args.ir.resolve() / label], cwd=root, check=True, stdout=sys.stderr)
    path.write_text(replace_once(src, "QR_SCREEN_ROWS: u64 = 65536", "QR_SCREEN_ROWS: u64 = 0"),
                    encoding="utf-8")
    exes["full"] = build(tmp, "full", ENTRY, ws)
    return exes


def measure(exe, precision, n, routine):
    r = json.loads(verify.run(exe, precision, str(n), routine)[0])
    if (r["single"] != (precision == "f32") or r["n"] != n or r["nrhs"] or r["upper"]
            or len(r["times_ns"]) != 11 or not all(isinstance(t, int) and t > 0 for t in r["times_ns"])
            or not 0 <= r["relative_error"] <= 50*n*verify.PRECISIONS[precision]):
        raise ValueError(r)
    return r


def run(args):
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    version = " ".join(verify.run(verify.BLOOD, "--version")).strip()
    if not version.startswith("blood 0.0.28 "):
        raise ValueError("Expected Blood 0.0.28")
    result = dict(blood=version, system=platform.system(), machine=platform.machine(),
                  cpus=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                  blas={name: v[0] for name, v in VERSIONS.items()}, cells=[])
    with tempfile.TemporaryDirectory(prefix="qr-study-") as temp:
        paths = programs(Path(temp), args)
        for routine, names in (("geqrf", ["scalar", "panel", "native", "inner", "release", "upstream"]),
                               ("geqp3", ["scalar", "panel", "native", "full"])):
            for n in (64, 256, 512):
                for precision in verify.PRECISIONS:
                    print(routine, precision, n, file=sys.stderr, flush=True)
                    records = {name: [] for name in names}
                    # Each provider occupies each position in the sequence once.
                    for pos in range(len(names)):
                        for name in names[pos:] + names[:pos]:
                            records[name].append(measure(paths[name], precision, n, routine))
                    cell = dict(routine=routine, precision=precision, n=n, rounds=len(names), providers={})
                    for name, rows in records.items():
                        if name in ("panel", "inner", "full"):
                            if any(a["relative_error"] != b["relative_error"]
                                   for a, b in zip(rows, records["scalar"])):
                                raise ValueError(f"Different final check for {name}")
                        times = [r["times_ns"] for r in rows]
                        cell["providers"][name] = dict(
                            median_ns=statistics.median(map(statistics.median, times)), times_ns=times,
                            **{k: max(r[k] for r in rows) for k in ("relative_error", "peak_rss_bytes",
                               "max_blood_allocs", "max_blood_bytes", "max_buffer_copies")})
                    result["cells"].append(cell)
                    if args.checkpoint:
                        args.checkpoint.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in VERSIONS:
        parser.add_argument("--" + name, type=Path, help="local pinned pkg/blas directory")
    parser.add_argument("--ir", type=Path, help="optional fresh directory for release IR")
    parser.add_argument("--checkpoint", type=Path, help="write results after each completed cell")
    print(json.dumps(run(parser.parse_args()), allow_nan=False))
