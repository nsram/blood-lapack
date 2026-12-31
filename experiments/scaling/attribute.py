"""Linux x86-64 controls for separating loop, layout, and BLAS costs on one thread."""
import argparse
from array import array
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(HERE.parent / "blocked")]
import verify
from compare import stage, VERSIONS


FLAGS = ["-O3", "-march=x86-64-v3", "-ffp-contract=off"]
BLOOD = verify.BLOOD


def build(tmp, name, entry, workspace):
    exe = tmp / name
    subprocess.run([BLOOD, "build", entry, "--release", "-o", exe], cwd=workspace,
                   check=True, stdout=sys.stderr)
    return exe


def make_programs(tmp, opts):
    programs = {}
    for kind in ("portable", "accelerated"):
        programs[kind] = build(tmp, kind, f"checks_{kind}.timing.main", ROOT)
    for variant in VERSIONS:
        staged = tmp / ("ws-" + variant)
        stage(staged, variant, getattr(opts, variant))
        programs[variant] = build(tmp, variant, "checks_blocked.timing.main", staged)
    ws = tmp / "controls"
    ws.mkdir()
    for directory in ("checks", "examples", "lapack", "tests"):
        shutil.copytree(ROOT / directory, ws / directory)
    shutil.copyfile(ROOT / "workspace.blood", ws / "workspace.blood")
    shutil.copyfile(HERE / "control.blood", ws / "checks/portable/src/control.blood")
    control = build(tmp, "control", "checks_portable.control.main", ws)
    programs["panel16"] = build(tmp, "panel16", "checks_portable.panel_timing.main", ROOT)
    # Blood 0.0.28 requires literals in both fixed-array positions.
    panel = ws / "lapack/src/panel.blood"
    original = panel.read_text(encoding="utf-8")
    if original.count("const PANEL: u64 = 16;") != 1 or original.count("; 16]") != 4:
        raise ValueError("Panel width source changed")
    for width in (8, 32, 64):
        name = f"panel{width}"
        panel.write_text(original.replace("PANEL: u64 = 16;", f"PANEL: u64 = {width};")
                         .replace("; 16]", f"; {width}]"), encoding="utf-8")
        programs[name] = build(tmp, name, "checks_portable.panel_timing.main", ws)
    panel.write_text(original, encoding="utf-8")
    if opts.ir:
        for tag, root, entry in (("production", ROOT, "timing"), ("controls", ws, "control"),
                                 ("panel", ROOT, "panel_timing")):
            subprocess.run([BLOOD, "build", "checks_portable."+entry+".main", "--release",
                            "--emit", "ir", "-o", opts.ir.resolve() / tag], cwd=root, check=True,
                           stdout=sys.stderr)
    for name in ("c", "checked_c"):
        flags = ["-DCHECK_INDICES"] if name == "checked_c" else []
        exe = tmp / name
        subprocess.run([opts.clang, "-std=c11", *FLAGS, *flags, "-Wall", "-Wextra", "-Werror",
                        HERE / "control.c", "-lm", "-o", exe], check=True)
        programs[name] = exe
    return programs, control


def compare_bits(programs, control, n):
    raw = json.loads(subprocess.check_output([control, str(n), "bits"]))
    if len(raw) != n*n:
        raise ValueError("Incomplete Blood factor")
    bits = array("Q", raw).tobytes()
    for k in ("c", "checked_c"):
        if subprocess.check_output([programs[k], str(n), "bits"]) != bits:
            raise ValueError(f"{k} changed the factor at order {n}")
    return hashlib.sha256(bits).hexdigest()


def measure(name, programs, control, n):
    if name in ("c", "checked_c"):
        cmd = [programs[name], str(n), "time"]
    elif name in ("prefixes", "update", "simd"):
        cmd = [control, str(n), name]
    else:
        cmd = [programs[name], "f64", str(n)]
    data = json.loads(subprocess.check_output(cmd))
    if isinstance(data, dict):
        if (data["n"] != n or data["single"] or data["upper"] or data["nrhs"]
                or not 0 <= data["relative_error"] <= 50*n*2**-52):
            raise ValueError(f"Invalid output {data}")
        data = data["times_ns"]
    if len(data) != 11 or any(type(t) is not int or t <= 0 for t in data):
        raise ValueError(f"Invalid timings {data}")
    return data


def run(opts):
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    version = subprocess.check_output([BLOOD, "--version"], text=True, stderr=subprocess.STDOUT).strip()
    if not version.startswith("blood 0.0.28 "):
        raise ValueError(version)
    report = dict(blood=version, clang=subprocess.check_output([opts.clang, "--version"],
                  text=True).splitlines()[0], flags=FLAGS, cpus=sorted(os.sched_getaffinity(0)),
                  blas={k: v[0] for k, v in VERSIONS.items()}, rounds=opts.rounds, warmups=3, orders={})
    with tempfile.TemporaryDirectory(prefix="potrf-cost-") as folder:
        programs, control = make_programs(Path(folder), opts)
        names = list(programs) + ["prefixes", "update", "simd"]
        for n in opts.orders:
            digest = compare_bits(programs, control, n)
            samples = {name: [] for name in names}
            for index in range(opts.rounds):
                start = (index*5) % len(names)
                for name in names[start:]+names[:start]:
                    samples[name].append(measure(name, programs, control, n))
            medians = {k: statistics.median(map(statistics.median, rows)) for k, rows in samples.items()}
            report["orders"][n] = dict(factor_sha256=digest, median_ns=medians, times_ns=samples)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clang", default="clang")
    parser.add_argument("--release", type=Path, help="local pkg/blas at the pinned release")
    parser.add_argument("--upstream", type=Path, help="local pkg/blas at the pinned comparison revision")
    parser.add_argument("--ir", type=Path, help="optional output directory for both Blood IR builds")
    parser.add_argument("--orders", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--rounds", type=int, default=5)
    opts = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("These controls target Linux x86-64-v3")
    if opts.rounds < 1 or not all(1 <= n <= 1024 for n in opts.orders) or len(set(opts.orders)) != len(opts.orders):
        parser.error("Use distinct orders in 1..1024 and positive rounds")
    print(json.dumps(run(opts), indent=2, allow_nan=False))
