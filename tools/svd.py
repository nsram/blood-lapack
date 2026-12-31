"""Thin SVD protocol shared by CI, Chromium and standalone timing rounds."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import tempfile

SHAPES = ((1, 1), (1, 7), (9, 1), (2, 2), (5, 3), (3, 5), (4, 4),
          (7, 7), (8, 9), (9, 8), (15, 15), (16, 16), (17, 17), (31, 13),
          (13, 31), (33, 32), (32, 33), (64, 64), (65, 33), (33, 65))
BENCH = ((16, 16), (128, 32), (32, 128), (64, 64), (128, 128))
PROVIDERS = {"scalar": ("portable", "svd"), "simd": ("portable", "svd_simd"),
             "native": ("accelerated", "svd")}
WITH_FAST = dict(PROVIDERS, fast=("portable", "svd_fast"))
EPS = {"f32": 2**-23, "f64": 2**-52}
METRICS = ("reconstruction", "left", "right", "spectrum", "projector")


def validate(record):
    rows, scales = record["cases"], record["scales"]
    expected = {(m, n, family, pad, single) for m, n in SHAPES for family in range(4)
                for pad in (0, 3) for single in (False, True)}
    keys = {(c["m"], c["n"], c["family"], c["pad"], c["single"]) for c in rows}
    if len(rows) != len(expected) or keys != expected:
        raise ValueError("Incomplete or duplicate thin SVD grid")
    powers = (-300, -200, -80, 0, 80, 140, 200, 280, 300)
    wanted = {(n, seed, power) for n in (2, 3, 5, 8, 16) for seed in range(25) for power in powers}
    actual = {(c["n"], c["seed"], c["power"]) for c in scales}
    if len(scales) != len(wanted) or actual != wanted:
        raise ValueError("Incomplete or duplicate SVD scale grid")
    for c in scales:
        if not all(0 <= c[key] <= 50*c["n"]*EPS["f64"] for key in METRICS[:4]):
            raise ValueError(f"Out-of-tolerance scaled SVD {c}")
    scale_stats = {k: max(c[k] for c in scales) for k in METRICS[:4]}
    scale_stats.update(count=len(scales), worst_fraction=max(
        max(c[k] for k in METRICS[:4]) / (50*c["n"]*EPS["f64"]) for c in scales))
    summary = {"cases": record, "scales": scale_stats}
    for typ, eps in EPS.items():
        group = [c for c in rows if c["single"] == (typ == "f32")]
        fractions = []
        for c in group:
            limit = 50 * max(c["m"], c["n"]) * eps
            for metric in METRICS:
                if not 0 <= c[metric] <= limit:
                    raise ValueError(f"Out-of-tolerance {typ} SVD {metric} {c}")
                fractions.append(c[metric] / limit)
        summary[typ] = {k: max(c[k] for c in group) for k in METRICS}
        summary[typ].update(count=len(group), worst_fraction=max(fractions))
    return summary


def validate_fast(record):
    # Each comparison checks the value guard and both strided output spans.
    # Four input families in each precision cover the grid and timed shapes.
    sizes = [(m, n, min(m, n)) for m, n in set(SHAPES + BENCH)]
    counts = dict(matrices=8*len(sizes),
                  values=8*sum(k+1 for m, n, k in sizes),
                  u=8*sum(m*k+2*(m-1) for m, n, k in sizes),
                  vt=8*sum(k*n+3*(k-1) for m, n, k in sizes))
    if any(type(record.get(key)) is not int or record[key] != count for key, count in counts.items()):
        raise ValueError("Incomplete SvdFast bit comparison with SvdSimd")
    grid = validate({key: record[key] for key in ("cases", "scales")})
    return {**grid, "comparison": counts}


def measure(exe, run, typ, m, n):
    rec = json.loads(run(exe, typ, str(m), str(n))[0])
    times = rec["times_ns"]
    if ((rec["m"], rec["n"], rec["single"]) != (m, n, typ == "f32") or len(times) != 11
            or not all(type(t) is int and t > 0 for t in times)
            or not all(0 <= rec[k] <= 50*max(m, n)*EPS[typ] for k in METRICS[:3])):
        raise ValueError(f"Invalid thin SVD timing {rec}")
    q1, median, q3 = statistics.quantiles(times, n=4, method="inclusive")
    rec.update(precision=typ, warmups=3, samples=len(times), median_ns=median, min_ns=min(times),
               max_ns=max(times), mean_ns=statistics.mean(times), stdev_ns=statistics.stdev(times),
               q1_ns=q1, q3_ns=q3)
    rec["peak_rss_bytes"] = rec["peak_rss_bytes"] or None
    return rec


def exercise(tmp, results, build, run, libraries, *, portable=False, detailed=True, rounds=1,
             providers=PROVIDERS):
    executables = {}
    for name, (kind, module) in providers.items():
        if portable and kind == "accelerated":
            continue
        prefix = f"checks_{kind}.{module}"
        grid = build(tmp, prefix + ".main", "svd-" + name)
        data = results[name] = dict(grid_bytes=grid.stat().st_size, timings=[])
        if libraries:
            data["libraries"] = libraries(grid, kind)
        check = validate_fast if name == "fast" else validate
        data["accuracy"] = check(json.loads(run(grid)[0]))
        if not detailed:
            data["accuracy"].pop("cases")
        if rounds:
            exe = build(tmp, prefix + "_timing.main", "svd-timing-" + name)
            data["timing_bytes"] = exe.stat().st_size
            if libraries:
                data["timing_libraries"] = libraries(exe, kind)
            executables[name] = exe
    # Rotate the first provider within each shape in successive rounds.
    names = list(executables)
    for r in range(rounds):
        start = r % len(names)
        for typ in EPS:
            for m, n in BENCH:
                group = {}
                for name in names[start:]+names[:start]:
                    rec = measure(executables[name], run, typ, m, n)
                    rec["round"] = r+1
                    group[name] = rec
                for name, rec in group.items():
                    rec["speedup_vs_scalar"] = group["scalar"]["median_ns"] / rec["median_ns"]
                    results[name]["timings"].append(rec)


def isolated_build(tmp, verify):
    """Flip only the rotation switch in a scratch workspace for the two controls."""
    root = verify.ROOT
    staged = tmp / "controls"
    staged.mkdir()
    shutil.copyfile(root / "workspace.blood", staged / "workspace.blood")
    for folder in ("lapack", "examples", "checks", "tests"):
        shutil.copytree(root / folder, staged / folder, ignore=shutil.ignore_patterns(".blood", ".git"))
    source = staged / "lapack/src/svd_core.blood"
    text = source.read_text(encoding="utf-8")
    for matrix, size in (("b", "h"), ("v", "k")):
        call = f"rotate(mut {matrix},p*{size},q*{size},{size},c,t,vector)"
        if text.count(call) != 1:
            raise ValueError(f"Review the SVD control build after a kernel change ({matrix})")
        text = text.replace(call, call.replace(",vector)", ",!vector)"))
    source.write_text(text, encoding="utf-8")

    def build(directory, entry, name):
        try:
            if name.endswith(("-rotations", "-dots")):
                verify.ROOT = staged
            return verify.build(directory, entry, name)
        finally:
            verify.ROOT = root

    return build


if __name__ == "__main__":
    import verify
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--portable-only", action="store_true")
    parser.add_argument("--fast", action="store_true", help="also test lapack.SvdFast")
    parser.add_argument("--isolate", action="store_true", help="add dot-only and rotation-only controls")
    opts = parser.parse_args()
    if opts.rounds < 1:
        parser.error("expected at least one round")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    report = {"blood": " ".join(verify.run(verify.BLOOD, "--version")).strip(), "svd": {}}
    with tempfile.TemporaryDirectory(prefix="svd-") as td:
        providers = dict(WITH_FAST if opts.fast else PROVIDERS)
        build = verify.build
        if opts.isolate:
            build = isolated_build(Path(td), verify)
            providers.update(rotations=PROVIDERS["scalar"], dots=PROVIDERS["simd"])
        exercise(Path(td), report["svd"], build, verify.run, verify.libraries,
                 portable=opts.portable_only, detailed=False, rounds=opts.rounds, providers=providers)
    print(json.dumps(report, indent=2, allow_nan=False))
