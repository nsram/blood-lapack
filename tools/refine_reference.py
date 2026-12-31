"""Compare Blood solutions to exact rational answers for the same binary inputs.

This check uses the Python standard library. Only matrix and RHS bits,
the job and stopping policy enter the temporary Blood client. Ill-conditioned
examples deliberately measure forward error separately from convergence.
"""
import argparse
from fractions import Fraction as Q
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from verify import BLOOD, ROOT

JOBS = ("lu", "transpose", "lower", "upper")
STATUSES = ("converged", "stagnated", "limit")
FALLBACKS = ("none", "range", "factor", "solve", "stagnated", "limit")


def cases():
    # The last flag selects cases also representable and nonsingular in f32.
    yield "rounding", "lu", [[1+2**-27]], [1], True
    yield "third", "lower", [[3]], [1], True
    yield "pivot", "lu", [[0, 1, 2], [2, 3, -1], [3, -4, 2]], [1, -4, 9], True
    yield "transpose", "transpose", [[2, -5, 1], [8, 1, -1], [2, -3, 9]], [2, 7, 3], True
    yield "spd", "upper", [[10, -3, 1], [-3, 6, 2], [1, 2, 9]], [4, -5, 3], True
    for job in ("lu", "lower"):
        for n in (4, 6, 9):
            a = [[1/(i+j+1) for j in range(n)] for i in range(n)]
            yield f"hilbert{n}", job, a, [1]*n, n == 4
        d = 2**-25
        yield "lost_pivot", job, [[1, 1], [1, 1+d]], [0, -d], False
    yield "narrow_range", "lu", [[2**-200, 0], [0, 2**200]], [2**-200, 2**200], False
    yield "large_solution", "lu", [[1e-30]], [1e30], False


def exact_solve(a, b):
    # Gaussian elimination on rational numbers gives an exact forward oracle.
    t = [row+[rhs] for row, rhs in zip(a, b, strict=True)]
    for i in range(len(t)):
        j = next(j for j in range(i, len(t)) if t[j][i])
        t[i], t[j] = t[j], t[i]
        t[i] = [v/t[i][i] for v in t[i]]
        for j in range(len(t)):
            if j != i:
                t[j] = [v-t[j][i]*u for v, u in zip(t[j], t[i], strict=True)]
    return [row[-1] for row in t]


def reference(a, b, x):
    exact = exact_solve(a, b)
    forward = max(abs(v-u) for v, u in zip(x, exact, strict=True))/max(map(abs, exact))
    worst = Q(0)
    for row, rhs in zip(a, b, strict=True):
        terms = [v*u for v, u in zip(row, x, strict=True)]
        denom = abs(rhs)+sum(map(abs, terms))
        if denom:
            worst = max(worst, abs(rhs-sum(terms))/denom)
    return float(forward), float(worst)


HARNESS = r"""namespace SCOPE

@derive(std.Json)
priv struct Answer {
    bits: Vec<u64>, start: f64, berr: f64, steps: u64, status: u64, fallback: u64,
    has_prior: bool, prior_steps: u64, prior_start: f64, prior_berr: f64,
}

priv fn answer(info: lapack.Refinement, bits: Vec<u64>) -> Answer {
    let col = info.columns[0]
    let status = match col.status { .Converged => 0u64, .Stagnated => 1, .Limit => 2 }
    let fallback = match info.fallback {
        .None => 0u64, .Range => 1, .Factor => 2, .Solve => 3, .Stagnated => 4, .Limit => 5,
    }
    let has_prior = info.prior.len()>0
    let prior = if has_prior { info.prior[0] } else { col }
    Answer { has_prior, prior_steps: prior.steps, prior_start: prior.initial_berr,
        prior_berr: prior.berr, bits: bits.clone(), start: col.initial_berr, berr: col.berr,
        steps: col.steps, status, fallback }
}

priv fn one(n: u64,op: u64,a: [f64],b: [f64],mode: u64) -> Answer
    needs { lapack.Lu,lapack.Lapack } fails { lapack.Error } {
    let opts = if mode==0 { lapack.RefineOptions { tolerance: 0.0,max_steps: 0 } }
        else if mode==2 { lapack.RefineOptions { tolerance: 0.0,max_steps: 10 } }
        else { lapack.drefine_options() }
    let prec: lapack.RefinePrecision = if mode==3 { .Mixed } else { .Double }
    let x = Vec.filled<f64>(n,0.0)
    let report = if op<2 {
        lapack.drefine_lu(if op==0 { .NoTrans } else { .Trans },n,1,a,n,b,1,mut x,1,prec,opts)?
    } else {
        lapack.drefine_spd(if op==2 { .Lower } else { .Upper },n,1,a,n,b,1,mut x,1,prec,opts)?
    }
    let bits: Vec<u64> = []
    for v in x { bits.push(v.to_bits()) }
    answer(report,bits)
}

priv fn small(n: u64,op: u64,a: [f32],b: [f32],mode: u64) -> Answer
    needs { lapack.Lu,lapack.Lapack } fails { lapack.Error } {
    let opts = if mode==0 { lapack.RefineOptions { tolerance: 0.0,max_steps: 0 } }
        else { lapack.srefine_options() }
    let x = Vec.filled<f32>(n,0.0)
    let report = if op<2 {
        lapack.srefine_lu(if op==0 { .NoTrans } else { .Trans },n,1,a,n,b,1,mut x,1,opts)?
    } else {
        lapack.srefine_spd(if op==2 { .Lower } else { .Upper },n,1,a,n,b,1,mut x,1,opts)?
    }
    let bits: Vec<u64> = []
    for v in x { bits.push(v.to_bits().to_u64()) }
    answer(report,bits)
}

pub fn SCOPE.refine_reference.main() fails { lapack.Error,std.sys.IoError } {
    let results: Vec<Answer> = []
    provide { LAYERS } {
CALLS
    }
    provide { std.sys.Host } { std.sys.Stdio.write_out(std.json.encode(results))? }
}
"""


def prepare():
    calls, inputs = [], []
    for name, job, a, b, both in cases():
        n = len(b)
        for single in ([False, True] if both else [False]):
            fmt, typ, fn = (">f", "f32", "small") if single else (">d", "f64", "one")
            raw = [struct.pack(fmt, v) for row in a for v in row]+[struct.pack(fmt, v) for v in b]
            data = [Q(struct.unpack(fmt, v)[0]) for v in raw]
            matrix = [data[n*i:n*(i+1)] for i in range(n)]
            if job == "transpose":
                matrix = list(map(list, zip(*matrix)))
            literals = [f"std.{typ}.from_bits(0x{v.hex()})" for v in raw]
            modes = ("plain32", "single") if single else ("plain64", "double", "strict", "mixed")
            calls.append(f"""        {{
            let a = [{",".join(literals[:n*n])}]
            let b = [{",".join(literals[n*n:])}]
            for mode in 0..{len(modes)}u64 {{ results.push({fn}({n},{JOBS.index(job)},a,b,mode)?) }}
        }}""")
            inputs.extend((name, job, mode, fmt, matrix, data[n*n:]) for mode in modes)
    return "\n".join(calls), inputs


def run(ws, kind):
    scope = "checks_"+kind
    layer = ("lapack.LuRef,lapack.Ref" if kind == "portable" else
             "lapack.native.Sys,lapack.native.LuLive,lapack.native.Live")
    calls, inputs = prepare()
    text = HARNESS.replace("SCOPE", scope).replace("LAYERS", layer).replace("CALLS", calls)
    (ws/"checks"/kind/"src"/"refine_reference.blood").write_text(text, encoding="utf-8")
    exe = ws/(kind+(".exe" if os.name == "nt" else ""))
    subprocess.run([BLOOD, "build", scope+".refine_reference.main", "--release", "-o", exe],
                   cwd=ws, check=True, stdout=subprocess.DEVNULL)
    output = json.loads(subprocess.check_output([exe], cwd=ws))
    results = []
    for (name, job, mode, fmt, a, b), raw in zip(inputs, output, strict=True):
        x = [Q(struct.unpack(fmt, bits.to_bytes(struct.calcsize(fmt), "big"))[0]) for bits in raw["bits"]]
        forward, berr = reference(a, b, x)
        row = dict(case=name, job=job, mode=mode, steps=raw["steps"], status=STATUSES[raw["status"]],
                   fallback=FALLBACKS[raw["fallback"]], initial_berr=raw["start"], reported=raw["berr"],
                   exact_berr=berr, forward=forward, solution_bits=raw["bits"])
        if raw["has_prior"] != (row["fallback"] in ("stagnated", "limit")):
            raise ValueError(f"Missing or unexpected mixed history {row}")
        for key in ("prior_start", "prior_berr", "prior_steps"):
            row[key] = raw[key] if raw["has_prior"] else None
        if raw["has_prior"] and not (0 <= row["prior_berr"] <= row["prior_start"] and
                                     0 <= row["prior_steps"] <= 10):
            raise ValueError(f"Invalid mixed history {row}")
        if (not math.isclose(berr, raw["berr"], rel_tol=5e-14, abs_tol=1e-30)
                or not 0 <= raw["berr"] <= raw["start"] <= 1.00000000000001
                or not 0 <= forward < math.inf):
            raise ValueError(f"Residual check failed {row}")
        tol = {"single": 2**-24, "double": 2**-53, "mixed": 2**-53}.get(mode, 0)
        if (raw["status"] == 0) != (raw["berr"] <= tol):
            raise ValueError(f"Inconsistent convergence status {row}")
        if name == "lost_pivot" and mode == "mixed" and row["fallback"] != "factor":
            raise ValueError(f"Missing f64 retry {row}")
        if name == "rounding" and mode == "strict" and (berr != 2**-55 or row["status"] != "stagnated"):
            raise ValueError(f"Lost product error {row}")
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable-only", action="store_true")
    opts = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    with tempfile.TemporaryDirectory(prefix="refine-") as td:
        ws = Path(td)
        shutil.copyfile(ROOT/"workspace.blood", ws/"workspace.blood")
        for folder in ("lapack", "examples", "checks", "tests"):
            shutil.copytree(ROOT/folder, ws/folder, ignore=shutil.ignore_patterns(".blood", ".git"))
        results = {"portable": run(ws, "portable")}
        if not opts.portable_only:
            results["accelerated"] = run(ws, "accelerated")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
