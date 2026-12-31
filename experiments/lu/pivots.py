"""Compare the step-65 pivot across the installed providers and both pinned Blood BLAS snapshots."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from measure import ROOT, VERSIONS, build, stage, verify


PROBE = """namespace checks_blocked

pub fn checks_blocked.lu_rounding.main() fails { lapack.Error,std.sys.IoError } {
    let rows = provide { blas.Ref,lapack.blocked.LuBlocked } { contract.lu_rounding()? }
    provide { std.sys.Host } { std.sys.Stdio.write_out("${std.json.encode(rows)}\\n")? }
}
"""


def run(args, tmp):
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    exe = build(tmp, "probe", "checks_accelerated.lu_rounding.main", ROOT)
    rows = verify.lu_decisions(json.loads(verify.run(exe)[0]))
    for name in VERSIONS:
        ws = tmp / ("ws-" + name)
        stage(ws, name, getattr(args, name))
        (ws / "checks/src/rounding.blood").write_text(PROBE, encoding="utf-8")
        exe = build(tmp, name, "checks_blocked.lu_rounding.main", ws)
        rows[name] = json.loads(verify.run(exe)[0])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in VERSIONS:
        parser.add_argument("--" + name, type=Path, help="local pinned pkg/blas directory")
    with tempfile.TemporaryDirectory(prefix="lu-pivots-") as td:
        print(json.dumps(run(parser.parse_args(), Path(td)), indent=2, allow_nan=False))
