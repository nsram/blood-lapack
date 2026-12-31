"""Ablate one optimization at a time in throwaway copies of the Blood sources."""
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import svd
import verify


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old!r}")
    return source.replace(old, new)


def counters(src):
    # Diagnostics run separately from the timed builds. Count only lookaheads
    # actually consumed. Stale or out-of-range projections must never qualify.
    src = change(src, "for _ in 0..limit {", """let seen = 0u64
    let kept = 0u64
    let rotations = 0u64
    for step in 0..limit {""")
    src = change(src, "let rho = if cached", "seen += 1\n                let rho = if cached")
    src = change(src, "{ saved/prod }", "{ kept += 1\n                    saved/prod }")
    src = change(src, "changed = true", "rotations += 1\n                changed = true")
    src = change(src, "priv fn fast_sweep(", "pub fn track(mut counts: [u64],")
    return change(src, "if !changed { return }", """if !changed {
            counts[0] = step+1
            counts[1] = seen
            counts[2] = rotations
            counts[3] = kept
            return
        }""")


def count_program(tmp, shape, source):
    # The numerical package stays free of I/O. Deliver counters to a
    # separate entry point using the timing harness's exact input.
    prefix = "priv fn fast_sweep("
    tracking = counters(source[source.index(prefix):])
    (tmp / "lapack/src/svd_fast.blood").write_text(source + tracking, encoding="utf-8")
    timing = (tmp / "tests/shared/src/svd_timing.blood").read_text(encoding="utf-8")
    init = timing[timing.index("    let a = "):timing.index("    let b: Vec")]
    (tmp / "tests/shared/src/count.blood").write_text("""namespace contract

pub fn svd_count(n: u64,single: bool) -> Vec<u64> fails { lapack.Error } {
    let m = n
    let k = n
""" + init + """
    let data = Vec.filled<f64>(n*n,0.0)
    for i in 0..n {
        for j in 0..n {
            let v = a[i*n+j]
            data[j*n+i] = if single { v.to_f32().to_f64() } else { v }
        }
    }
    let _ = lapack.jacobi.rescale(mut data)?
    let basis = Vec.filled<f64>(n*n,0.0)
    let d = Vec.filled<f64>(n,0.0)
    let counts = Vec.filled<u64>(4,0)
    lapack.svd.track(mut counts,n,n,mut data,mut basis,mut d,64)?
    move counts
}
""", encoding="utf-8")
    (tmp / "checks/portable/src/count.blood").write_text(r"""namespace checks_portable

pub fn checks_portable.count.main() fails { lapack.Error, std.sys.IoError } {
    let args = provide { std.sys.SystemEnv } { std.os.args() }
    let result = contract.svd_count(128,args[0]=="f32")?
    provide { std.sys.Host } { std.sys.Stdio.write_out("${std.json.encode(result)}\n")? }
}
""", encoding="utf-8")
    exe = verify.build(tmp, "checks_portable.count.main", "counts-" + shape)
    for path in ("tests/shared/src/count.blood", "checks/portable/src/count.blood"):
        (tmp / path).unlink()
    return exe


def disable_lookahead(src):
    # Remove both vector and tail reads of the next column. The remaining
    # third result is zero and ready is always false.
    for line in ("let other = std.simd.f64x4.load_slice(b[next..next+h],i)",
                 "dot4 = dot4 + a*other", "partial += a*b[next+j]"):
        src = change(src, line, "")
    return change(src, "ready = true", "ready = false")


def separate_norms(src):
    for line in ("xx = xx + a*a", "yy = yy + z*z", "ss += a*a", "rr += z*z"):
        src = change(src, line, "")
    for index, acc in (("p", "xx"), ("q", "yy")):
        src = change(src, f"length_or_retry(mut b,{index}*h,h,{acc})",
                     f"after_rotation(mut b,{index}*h,h,true)")
    return src


def build(tmp, shape, src):
    code = tmp / "lapack/src/svd_fast.blood"
    paired = disable_lookahead(src)
    programs = {"counts": count_program(tmp, shape, src)}
    for name, text in (("simd", src), ("fast", src),
                       ("paired", paired), ("separate", separate_norms(paired))):
        code.write_text(text, encoding="utf-8")
        module = "svd_simd" if name == "simd" else "svd_fast"
        prefix = "checks_portable." + module
        if name in ("paired", "separate"):
            grid = verify.build(tmp, prefix + ".main", name + "-grid-" + shape)
            svd.validate_fast(json.loads(verify.run(grid)[0]))
        programs[name] = verify.build(tmp, prefix + "_timing.main", name + "-" + shape)
    return programs


def measure(programs, typ, n):
    numbers = json.loads(verify.run(programs["counts"], typ)[0])
    stats = dict(zip(("sweeps", "pairs", "rotations", "reused"), numbers, strict=True))
    names = ["simd", "separate", "paired", "fast"]
    records = {name: [] for name in names}
    errors = set()
    for r in range(8):
        i = r % len(names)
        for name in names[i:]+names[:i]:
            sample = svd.measure(programs[name], verify.run, typ, n, n)
            errors.add(tuple(sample[k] for k in svd.METRICS[:3]))
            records[name].append(sample["times_ns"])
    if len(errors) != 1:
        raise ValueError(f"Disagreement on reconstruction or orthogonality at {n}")
    medians = {k: statistics.median(map(statistics.median, v)) for k, v in records.items()}
    return dict(precision=typ, n=n, **stats, median_ns=medians, times_ns=records,
                errors=dict(zip(svd.METRICS[:3], errors.pop())))


def main():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    with tempfile.TemporaryDirectory(prefix="svd-controls-") as folder:
        tmp = Path(folder)
        for name in ("checks", "lapack", "tests", "examples"):
            shutil.copytree(ROOT / name, tmp / name)
        shutil.copyfile(ROOT / "workspace.blood", tmp / "workspace.blood")
        verify.ROOT = tmp
        source = (tmp / "lapack/src/svd_fast.blood").read_text(encoding="utf-8")
        results = {}
        for shape in ("dense", "identity"):
            if shape == "identity":
                timing = tmp / "tests/shared/src/svd_timing.blood"
                code = change(timing.read_text(encoding="utf-8"), "let a = qr_design(m,n,false)",
                              "let a = Vec.filled<f64>(m*n,0.0)\n    for i in 0..k { a[i*n+i] = 1.0 }")
                timing.write_text(code, encoding="utf-8")
            print(shape, file=sys.stderr, flush=True)
            programs = build(tmp, shape, source)
            types = ("f64", "f32") if shape == "dense" else ("f64",)
            results[shape] = [measure(programs, typ, 128) for typ in types]
        print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
