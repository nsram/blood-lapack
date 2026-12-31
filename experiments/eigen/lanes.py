"""Count packed and scalar iterations of rotate_basis in two Linux x64 builds.

Run controls.py --ir first. This diagnostic targets the specific assembly
shape seen with Clang 19. Never take timings from the instrumented programs.
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


COUNTERS = r"""
#include <stdio.h>
unsigned long long packed, scalar, checked, second;
__attribute__((destructor)) static void counts(void) {
    fprintf(stderr, "%llu %llu %llu %llu\n", packed, scalar, checked, second);
}
"""


def instrument(asm, plain):
    start = re.search(r"^blood\$lapack_lapack\.eigen\.ql\$\w+:", asm, re.M)
    if not start:
        raise ValueError("QL was renamed or inlined")
    end = asm.index("\n.Lfunc_end", start.end())
    body = asm[start.end():end]
    for kind, suffix, mov, step in (("packed", "pd", "upd", "addq"), ("scalar", "sd", "sd", "leaq")):
        # Both loops store left, then form and store right. The induction
        # update and compare set the flags for the branch after the stores.
        pattern = (rf"^\s*vsub{suffix}\t.*\n\tvmov{mov}\t.*\n"
                   rf"\tvmul{suffix}\t.*\n\tvmul{suffix}\t.*\n"
                   rf"\tvadd{suffix}\t.*\n\tvmov{mov}\t.*\n"
                   rf"(?=\t{step}\t.*\n(?:\tmovq\t.*\n)?\t(?:cmpq|decq)\t)")
        hits = list(re.finditer(pattern, body, re.M))
        if len(hits) != 1 or (kind == "packed" and "%ymm" not in hits[0][0]):
            raise ValueError(f"Review {kind} loop in this compiler build")
        i = hits[0].end()
        body = body[:i] + f"\tincq\t{kind}(%rip)\n" + body[i:]
    if plain:
        # Count entries into the two parts of LLVM's memory check. Each
        # inserted increment precedes a fresh flag-setting comparison.
        blocks = list(re.finditer(r"^\.LBB\d+_\d+:\s+# %vector\.memcheck\d+\n", body, re.M))
        if len(blocks) != 1:
            raise ValueError("Review memory check in this compiler build")
        a = blocks[0].end()
        b = body.index("%vector.ph", a)
        code = body[a:b]
        if code.count("setb") != 2 or code.count("jne") != 1 or code.count("jb") != 1:
            raise ValueError("Review guard branches")
        first = body.index("\tcmpq", a, b)
        last = body.rindex("\tcmpq", a, b)
        body = (body[:first] + "\tincq\tchecked(%rip)\n" + body[first:last]
                + "\tincq\tsecond(%rip)\n" + body[last:])
    return asm[:start.end()] + body + asm[end:]


def build(folder, tmp):
    manifest = (folder / "MANIFEST.txt").read_text()
    flags = shlex.split(re.search("^cflags: (.*)$", manifest, re.M)[1])
    linked = []
    for src in sorted(folder.glob("*.ll")):
        obj = tmp / (src.stem + ".o")
        if re.search(r"^define .*\.ql_steps\$", src.read_text(), re.M):
            code = subprocess.check_output(["clang", *flags, "-S", src, "-o", "-"], text=True)
            subprocess.run(["clang", "-x", "assembler", "-c", "-", "-o", obj],
                           input=instrument(code, folder.name == "plain"), text=True, check=True)
        else:
            subprocess.run(["clang", *flags, "-c", src, "-o", obj], check=True)
        linked.append(obj)
    counts = tmp / "counts.c"
    counts.write_text(COUNTERS)
    exe = tmp / "probe"
    subprocess.run(["clang", *linked, counts, "-lm", "-o", exe], check=True)
    return exe


def run(folder):
    result = {}
    for name in ("ql", "plain"):
        with tempfile.TemporaryDirectory() as td:
            exe = build(folder / name, Path(td))
            result[name] = []
            for n in (127, 128, 256):
                proc = subprocess.run([exe, "f64", str(n), "vectors"], check=True,
                                      text=True, capture_output=True)
                packed, scalar, checked, second = map(int, proc.stderr.split())
                r = json.loads(proc.stdout)
                if not (r["n"] == n and r["vectors"] and (4*packed + scalar) % (14*n) == 0
                        and 0 < 4*packed + scalar and r["residual"] <= 50*n*2**-52):
                    raise ValueError("Unexpected iteration count or residual")
                result[name].append(dict(n=n, packed=packed, scalar=scalar,
                                         memory_checks=checked, second_checks=second,
                                         rotations_per_call=(4*packed + scalar)//(14*n)))
    for a, b in zip(result["ql"], result["plain"]):
        if a["rotations_per_call"] != b["rotations_per_call"]:
            raise ValueError("Rotation counts changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir", type=Path)
    print(json.dumps(run(parser.parse_args().ir)))
