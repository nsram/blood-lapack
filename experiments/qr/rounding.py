"""Run the cancellation case from qr_panel_tests.blood on five QR implementations."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "experiments/blocked"), str(ROOT / "experiments/scaling")]
import verify
from attribute import build
from compare import VERSIONS, stage


def probe_source(package, providers):
    # Reuse the test setup and both GEQRF calls. Observe other providers
    # without imposing the portable arithmetic contract on them.
    source = (ROOT / "checks/portable/src/qr_panel_tests.blood").read_text(encoding="utf-8")
    _, start, section = source.partition('test "QR panel reduces rows')
    setup, stop, tail = section.partition('    provide { lapack.QrPanel } {')
    calls, end, _ = tail.partition('\n    }\n    assert ts[0]')
    if not (start and stop and end and 'sgeqrf(' in calls and 'dgeqrf(' in calls):
        raise ValueError("QR cancellation test changed")
    setup = setup.split('\n', 1)[1]
    columns, = re.findall(r'for j in (\[[0-9u, ]+\])', setup)
    command = '\n'.join(f'    provide {{ {provider},std.sys.Host }} {{ probe()? }}' for provider in providers)
    return f"""namespace {package}

@derive(std.Json)
priv struct Entry {{ col: u64, magnitude: f64, single: f32, double: f64 }}

priv fn probe() needs {{ lapack.Qr,std.sys.Stdio }} fails {{ lapack.Error,std.sys.IoError }} {{
{setup}
    let magnitudes: Vec<f64> = []
    for j in {columns} {{ magnitudes.push(d[n+j]/2.0) }}
{calls}
    let rows: Vec<Entry> = []
    for j in {columns} {{
        rows.push(Entry {{ col: j, magnitude: magnitudes[rows.len()], single: s[j], double: d[j] }})
    }}
    std.sys.Stdio.write_out("${{std.json.encode(rows)}}\\n")?
}}

pub fn {package}.rounding.main() fails {{ lapack.Error,std.sys.IoError }} {{
{command}
}}
"""


def run(args, tmp):
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    installed = {"scalar": "lapack.QrRef", "panel": "lapack.QrPanel",
                 "native": "lapack.native.Sys,lapack.native.QrLive"}
    records = {}
    for name in ("installed", *VERSIONS):
        ws = tmp / ("ws-" + name)
        if name == "installed":
            for directory in ("lapack", "checks", "tests", "examples"):
                shutil.copytree(ROOT / directory, ws / directory)
            shutil.copyfile(ROOT / "workspace.blood", ws / "workspace.blood")
            package, path, providers = "checks_accelerated", ws / "checks/accelerated/src", installed
        else:
            stage(ws, name, getattr(args, name))
            package, path = "checks_blocked", ws / "checks/src"
            providers = {name: "blas.Ref,lapack.blocked.QrBlocked"}
        (path / "rounding.blood").write_text(probe_source(package, providers.values()), encoding="utf-8")
        exe = build(tmp, name, package + ".rounding.main", ws)
        lines = verify.run(exe)[0].splitlines()
        if len(lines) != len(providers):
            raise ValueError("Missing QR probe output")
        for provider, line in zip(providers, lines):
            rows = json.loads(line)
            if len(rows) != 4 or not all(math.isfinite(r[k]) for r in rows for k in ("single", "double")):
                raise ValueError(f"Invalid probe output for {provider}")
            records[provider] = rows
    if records["scalar"] != records["panel"]:
        raise ValueError("QrPanel changed the ordered scalar result")
    return dict(blood=" ".join(verify.run(verify.BLOOD, "--version")).strip(), system=platform.system(),
                machine=platform.machine(), blas={k: v[0] for k, v in VERSIONS.items()},
                row_zero_based=0, exact=0, results=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in VERSIONS:
        parser.add_argument("--" + name, type=Path, help="local pinned pkg/blas directory")
    with tempfile.TemporaryDirectory(prefix="qr-rounding-") as td:
        print(json.dumps(run(parser.parse_args(), Path(td)), indent=2, allow_nan=False))
