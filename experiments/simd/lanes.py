"""Count work in unrolled and ordinary QL row loops from ql.py --ir.

Narrow diagnostic for the measured x86-64 Clang 19 assembly. Results from
these instrumented executables are for path identification only.
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

from ql import NAMES


def instrument(asm):
    # Identify the two stores by the arithmetic around them. Some packed
    # loops handle eight pairs. Insert the counter before the induction
    # update and its flag-setting compare. No branch consumes our flags.
    forms = {
        "scalar": "vsubsd vmovsd vmulsd vmulsd vaddsd vmovsd",
        "four": "vsubpd vmovupd vmulpd vmulpd vaddpd vmovupd",
        "eight": "vsubpd vmulpd vsubpd vmovupd vmovupd vmulpd vmulpd vmulpd "
                 "vaddpd vmulpd vaddpd vmovupd vmovupd",
    }
    sections = re.findall(r"^blood\$lapack_lapack\.eigen\.ql(?:_steps)?\$\w+:.*?^\.Lfunc_end",
                          asm, re.M | re.S)
    found = set()
    for section in sections:
        body = section
        for name, ops in forms.items():
            pattern = "".join(r"^\t" + op + r"\t.*\n" for op in ops.split())
            pattern += r"(?=\t(?:addq|leaq)\t.*\n(?:\tmovq\t.*\n)?\t(?:decq|cmpq)\t)"
            matches = list(re.finditer(pattern, body, re.M))
            if not matches:
                continue
            if len(matches) != 1 or name in found or (name != "scalar" and "%ymm" not in matches[0][0]):
                raise ValueError(f"Review {name} loop in this compiler build")
            found.add(name)
            i = matches[0].end()
            body = body[:i] + f"\tincq\t{name}(%rip)\n" + body[i:]
        asm = asm.replace(section, body, 1)
    if found not in ({"scalar", "four"}, {"scalar", "eight"}):
        raise ValueError(f"Expected one packed and one scalar loop, found {found}")
    return asm


def probe(folder, tmp):
    flags = shlex.split(re.search("^cflags: (.*)$", (folder / "MANIFEST.txt").read_text(), re.M)[1])
    objects = []
    for src in sorted(folder.glob("*.ll")):
        obj = tmp / (src.stem + ".o")
        if re.search(r"^define .*\.ql_steps\$", src.read_text(), re.M):
            asm = subprocess.check_output(["clang", *flags, "-S", src, "-o", "-"], text=True)
            subprocess.run(["clang", "-x", "assembler", "-c", "-", "-o", obj],
                           text=True, input=instrument(asm), check=True)
        else:
            subprocess.run(["clang", *flags, "-c", src, "-o", obj], check=True)
        objects.append(obj)
    counts = tmp / "counts.c"
    counts.write_text(r"""
#include <stdio.h>
unsigned long long scalar, four, eight;
__attribute__((destructor)) static void report(void) {
    fprintf(stderr, "%llu %llu %llu\n", scalar, four, eight);
}
""")
    exe = tmp / "probe"
    subprocess.run(["clang", *objects, counts, "-lm", "-o", exe], check=True)
    results = []
    for n in (127, 128, 256):
        p = subprocess.run([exe, "f64", str(n), "vectors"], text=True, capture_output=True, check=True)
        scalar, four, eight = map(int, p.stderr.split())
        row = json.loads(p.stdout)
        pairs = scalar + 4*four + 8*eight
        if (row["n"] != n or not row["vectors"] or not pairs or pairs % (14*n) or
                not 0 <= row["residual"] <= 50*n*2**-52):
            raise ValueError("Unexpected rotations or residual")
        results.append(dict(n=n, scalar=scalar, four=four, eight=eight, rotations_per_call=pairs//(14*n)))
    return results


def run(ir):
    data = {}
    for name in NAMES[:-1]:
        with tempfile.TemporaryDirectory() as td:
            data[name] = probe(ir / name, Path(td))
        if [r["rotations_per_call"] for r in data[name]] != [r["rotations_per_call"] for r in data["previous"]]:
            raise ValueError("The rotation schedules differ")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir", type=Path)
    print(json.dumps(run(parser.parse_args().ir), indent=2))
