"""One-thread LU controls. Run from the repo root. No source edits outside the temporary workspace."""
import argparse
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(HERE.parent / "blocked"), str(HERE.parent / "scaling")]
import verify
from attribute import build
from compare import stage, VERSIONS


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Control source changed near {before}")
    return text.replace(before, after)


def plain_update(ws):
    """Keep the identical panel layout, substituting one loop for the explicit vectors."""
    path = ws / "lapack/src/lu_panel.blood"
    code = path.read_text(encoding="utf-8")
    code, groups = re.subn(r"^ +let x\d+ = std\.simd\..+?\n", "", code, flags=re.M)
    code, loops = re.subn(r"^ +let scale = std\.simd\..+?\n(?: +x\d+ = .+?\n)+",
                          "                        for j in 0..LU_STRIP { row[j] -= value*u[j] }\n",
                          code, flags=re.M)
    code, stores = re.subn(r"^ +std\.simd\..+?\.store_slice\(.+?\n", "", code, flags=re.M)
    if (groups, loops, stores) != (12, 2, 12) or "std.simd" in code:
        raise ValueError("Unexpected SIMD kernel")
    path.write_text(code, encoding="utf-8")


def column_control(ws):
    """Only for the timing driver's square, contiguous GETRF input. Preserve validation."""
    path = ws / "lapack/native/src/lu.blood"
    code = path.read_text(encoding="utf-8")
    for p in ("s", "d"):
        # On square, unpadded input, both layouts cover the same span and diagonal.
        # Exclude tiny pivots instead of timing a scaled retry on a modified buffer.
        code = replace_once(code, f"        {p}factor(m,n,mut a,lda,mut piv)?", f"""\
        if m==0 || m!=n || n!=lda {{ fail lapack.Error.ArithmeticFailure }}
        lapack.lu.{p}check_input(m,n,a,lda,piv.len())?
        let info = Sys.{p}getrf(m.to_i32(),n.to_i32(),mut a,mut piv)
        lu_info(info,n)?
        if {p}tiny(m,n,a) {{ fail lapack.Error.ArithmeticFailure }}
        lapack.lu.{p}finish(m,n,a,lda,piv)?""")
    path.write_text(code, encoding="utf-8")
    path = ws / "tests/shared/src/lu_timing.blood"
    code = path.read_text(encoding="utf-8")
    code = replace_once(code, "    let times_ns =", """\
    if op!=0 { fail .BadFactor }
    for i in 0..n {
        for j in 0..n {
            if single { c[j*n+i] = input[i*n+j].to_f32() }
            else { a[j*n+i] = input[i*n+j] }
        }
    }
    let times_ns =""")
    code = replace_once(code, "            if !reuse { relative_error =", """\
            for i in 0..n {
                for j in 0..i {
                    let v = d[i*n+j]
                    d[i*n+j] = d[j*n+i]
                    d[j*n+i] = v
                }
            }
            if !reuse { relative_error =""")
    path.write_text(code, encoding="utf-8")


def programs(tmp, args):
    paths = {}
    for name, target in (("scalar", "portable.lu"), ("native", "accelerated.lu"),
                         ("panel", "portable.lu_panel")):
        paths[name] = build(tmp, name, f"checks_{target}_timing.main", ROOT)
    for variant in VERSIONS:
        ws = tmp / ("ws-" + variant)
        stage(ws, variant, getattr(args, variant))
        paths[variant] = build(tmp, variant, "checks_blocked.lu_timing.main", ws)
    ws = tmp / "controls"
    ws.mkdir()
    for folder in ("lapack", "checks", "tests", "examples"):
        shutil.copytree(ROOT / folder, ws / folder)
    shutil.copyfile(ROOT / "workspace.blood", ws / "workspace.blood")
    plain_update(ws)
    entry = "checks_portable.lu_panel_timing.main"
    paths["loop"] = build(tmp, "loop", entry, ws)
    if args.ir:
        for name, source in (("panel", ROOT), ("loop", ws)):
            subprocess.run([verify.BLOOD, "build", entry, "--release", "--emit", "ir", "-o",
                            args.ir.resolve() / name], cwd=source, check=True, stdout=sys.stderr)
    column_control(ws)
    paths["column"] = build(tmp, "column", "checks_accelerated.lu_timing.main", ws)
    return paths


def measure(exe, precision, n, op):
    record = json.loads(verify.run(exe, precision, str(n), str(op))[0])
    times = record["times_ns"]
    if (record["n"] != n or record["single"] != (precision == "f32") or record["upper"]
            or record["nrhs"] != (8 if op else 0) or len(times) != 11
            or not all(isinstance(t, int) and t > 0 for t in times)
            or not 0 <= record["relative_error"] <= 50*n*verify.PRECISIONS[precision]):
        raise ValueError(record)
    return record


def run(args):
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    version = " ".join(verify.run(verify.BLOOD, "--version")).strip()
    if not version.startswith("blood 0.0.28 ") or args.rounds < 1:
        raise ValueError("Expected Blood 0.0.28 and a positive round count")
    report = dict(blood=version, system=platform.system(), machine=platform.machine(),
                  cpus=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                  blas={k: v[0] for k, v in VERSIONS.items()}, rounds=args.rounds, cells=[])
    with tempfile.TemporaryDirectory(prefix="lu-") as td:
        paths = programs(Path(td), args)
        for n, op in [(64, 0), (128, 0), (256, 0), (512, 0), (512, 3)]:
            for precision in verify.PRECISIONS:
                print(verify.LU_ROUTINES[op], precision, n, file=sys.stderr, flush=True)
                names = [k for k in paths if k != "column" or op == 0]
                data = {k: [] for k in names}
                for i in range(args.rounds):
                    pos = (i*5) % len(names)
                    for name in names[pos:] + names[:pos]:
                        data[name].append(measure(paths[name], precision, n, op))
                stats = {}
                for name, rows in data.items():
                    times = [r["times_ns"] for r in rows]
                    if name in ("panel", "loop", "column"):
                        ref = data["native" if name == "column" else "scalar"]
                        if any(a["relative_error"] != b["relative_error"] for a, b in zip(rows, ref)):
                            raise ValueError(f"Different reconstruction or solve error for {name}")
                    stats[name] = dict(median_ns=statistics.median(map(statistics.median, times)),
                                       times_ns=times, **{k: max(r[k] for r in rows) for k in
                                       ("relative_error", "peak_rss_bytes", "max_blood_allocs",
                                        "max_blood_bytes", "max_buffer_copies")})
                report["cells"].append(dict(routine=verify.LU_ROUTINES[op], n=n, precision=precision,
                                            providers=stats))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in VERSIONS:
        parser.add_argument("--" + name, type=Path, help="local pinned pkg/blas directory")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--ir", type=Path, help="optional new directory for release IR")
    print(json.dumps(run(parser.parse_args()), allow_nan=False))
