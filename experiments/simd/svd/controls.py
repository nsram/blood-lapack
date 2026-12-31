"""Paired SvdFast controls for Blood 0.0.28 and Linux x86-64 Clang 19."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import svd
import verify

SOURCE = Path("lapack/src/svd_fast.blood")
ENTRY = "checks_portable.svd_fast_timing.main"


def variants(code):
    def undo(text, matrix, n, lane, columns):
        for col in columns:
            key = f"{matrix}[{col}..{col}+{n}],{lane}"
            if text.count(key) != (1 if col == "next" else 2):
                raise ValueError("Review the SVD source before running these controls")
            text = text.replace(key, f"{matrix},{col}+{lane}")
        return text

    def fused_only(text):
        return undo(text, "a", "n", "j", ("x", "y"))

    def right_only(text):
        return undo(text, "b", "h", "i", ("x", "y", "next"))

    offsets = right_only(fused_only(code))
    preflight = offsets.replace("    let cv =", """    assert x+h<=b.len() && y+h<=b.len() && next+h<=b.len()
    let cv =""", 1).replace("    let tail = n/4*4", """    assert x+n<=a.len() && y+n<=a.len()
    let tail = n/4*4""")
    return dict(offsets=offsets, preflight=preflight, fused=fused_only(code),
                right=right_only(code), views=code)


def scan(asm):
    # Check this build's inner loops by floating-point instruction mix.
    region = re.search(r"^blood[^:]*\.svd\.jacobi\$.*?^\.Lfunc_end", asm, re.M | re.S)
    if not region:
        raise ValueError("Review inlining of the Jacobi routine")
    code = region[0]
    result = {}
    for head in re.finditer("This Inner Loop Header: Depth=4\n", code):
        start = code.rindex("\n.LBB", 0, head.end()) + 1
        label = code[start:code.index(":", start)]
        end = code.find("\t" + label + "\n", head.end())
        if end < 0:
            continue
        loop = code[start:end]
        mix = tuple(loop.count(op) for op in ("vmulpd", "vaddpd", "vsubpd"))
        if mix not in ((7, 4, 1), (14, 8, 2), (4, 1, 1), (8, 2, 2)) or "%ymm" not in loop:
            continue
        name = "fused" if mix[0] % 7 == 0 else "right"
        if name in result:
            # Clang can vectorize a scalar tail separately. Inspect the
            # first full-width body of each loop, before any tail.
            continue
        traps = []
        for jump in re.findall(r"\tj\w+\t(\.LBB\w+)\n", loop):
            dest = re.search(r"^" + re.escape(jump) + r":.*?callq\s+__blood_trap_(\w+)",
                             code, re.M | re.S)
            if not dest or dest[1] not in ("bounds_check", "integer_overflow"):
                raise ValueError("Review inner loop branches")
            traps.append(dest[1])
        result[name] = dict(bounds=traps.count("bounds_check"), overflow=traps.count("integer_overflow"),
                            pairs_per_iteration=4*mix[2], vmulpd=mix[0], vaddpd=mix[1], vsubpd=mix[2])
    if set(result) != {"fused", "right"}:
        raise ValueError("Review generated code for this compiler")
    return result


def compiled(tmp, key, extra):
    folder = tmp / ("ir-" + key)
    verify.run(verify.BLOOD, "build", ENTRY, "--release", "--emit", "ir", "-o", folder)
    flags = shlex.split(re.search("^cflags: (.*)$", (folder / "MANIFEST.txt").read_text(), re.M)[1])
    shard, = [p for p in folder.glob("*.ll")
              if re.search(r"^define .*\.svd\.fast_sweep\$", p.read_text(), re.M)]

    def inspect(*options):
        return scan(subprocess.check_output(["clang", *flags, *options, "-S", shard, "-o", "-"],
                                            text=True))

    loops = {key: inspect()}
    programs = {key: verify.build(tmp, ENTRY, key)}
    if extra:
        name = key + "_no_unroll"
        loops[name] = inspect("-fno-unroll-loops")
        subprocess.run(["sh", "bootstrap.sh"], cwd=folder, check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, CC="clang", JOBS="2"))
        out = folder / ".obj"
        subprocess.run(["clang", *flags, "-fno-unroll-loops", "-c", shard,
                        "-o", out / (shard.name + ".o")], check=True)
        programs[name] = tmp / name
        subprocess.run(["clang", *sorted(out.glob("*.o")), "-lm", "-o", programs[name]], check=True)
    return programs, loops


def measure(programs, names, typ, n, rounds):
    samples = {name: [] for name in names}
    errors = set()
    for r in range(rounds):
        pos = r % len(names)
        for name in names[pos:]+names[:pos]:
            trial = svd.measure(programs[name], verify.run, typ, n, n)
            samples[name].append(trial["times_ns"])
            errors.add(tuple(trial[k] for k in (*svd.METRICS[:3], "max_blood_allocs",
                                                 "max_blood_bytes", "max_buffer_copies")))
    if len(errors) != 1:
        raise ValueError("SVD errors or heap counters changed")
    medians = {k: statistics.median(map(statistics.median, v)) for k, v in samples.items()}
    print(typ, n, medians, file=sys.stderr, flush=True)
    return dict(precision=typ, n=n, median_ns=medians, times_ns=samples,
                checks=dict(zip((*svd.METRICS[:3], "max_blood_allocs", "max_blood_bytes",
                                 "max_buffer_copies"), errors.pop())))


def run(tmp):
    for path in ("lapack", "checks", "examples", "tests"):
        shutil.copytree(ROOT / path, tmp / path)
    shutil.copy(ROOT / "workspace.blood", tmp)
    verify.ROOT = tmp
    programs = {}
    loops = {}
    reference = None
    for key, text in variants((ROOT / SOURCE).read_text()).items():
        print(key, file=sys.stderr, flush=True)
        (tmp / SOURCE).write_text(text)
        grid = verify.build(tmp, "checks_portable.svd_fast.main", "grid-" + key)
        data = verify.run(grid)[0]
        comparison = svd.validate_fast(json.loads(data))["comparison"]
        if reference is not None and data != reference:
            raise ValueError(f"{key} changed a grid observation")
        reference = data
        paths, assembly = compiled(tmp, key, key in ("offsets", "views"))
        programs.update(paths)
        loops.update(assembly)
    names = list(programs)
    trials = [measure(programs, names, "f64", n, len(names)) for n in (64, 128)]
    for typ, n, rounds in (("f32", 128, 6), ("f64", 256, 4)):
        trials.append(measure(programs, ["offsets", "views"], typ, n, rounds))
    return dict(blood=" ".join(verify.run(verify.BLOOD, "--version")).strip(),
                clang=verify.run("clang", "--version")[0].splitlines()[0],
                affinity=sorted(os.sched_getaffinity(0)), grid_comparison=comparison, loops=loops,
                timings=trials, source_sha256={str(SOURCE): hashlib.sha256((ROOT / SOURCE).read_bytes()).hexdigest()})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="svd-views-") as td:
        print(json.dumps(run(Path(td)), allow_nan=False))
