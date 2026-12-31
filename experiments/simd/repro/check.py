"""Count x86-64 rotation work in the standalone example in issue.md.

Only the rotation shard uses the requested --clang compilers. The other
objects and link use Blood's configured compiler. No timings are collected.
"""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

COUNTERS = r"""
#include <stdio.h>
unsigned long long packed, scalar;
__attribute__((destructor)) static void report(void) {
    fprintf(stderr, "%llu %llu\n", packed, scalar);
}
"""


def instrument(asm):
    # Each pair entails one subtraction. Count instructions, including each
    # copy in unrolled loops. The loop comparison resets the integer flags.
    start = re.search(r"^blood\$rows_rows\.rotate\$\w+:", asm, re.M)
    if not start:
        raise ValueError("Cannot locate rotate. Check compiler output.")
    end = asm.index("\n.Lfunc_end", start.end())
    body = asm[start.end():end]
    for op, register, counter in (("vsubpd", "ymm", "packed"), ("vsubsd", "xmm", "scalar")):
        pattern = rf"^\t{op}\t%{register}.*$"
        if not re.search(pattern, body, re.M) or len(re.findall(pattern, body, re.M)) != body.count(op):
            raise ValueError(f"Review {op} instructions on this compiler.")
        body = re.sub(pattern, lambda m: m[0] + f"\n\tincq\t{counter}(%rip)", body, flags=re.M)
    return asm[:start.end()] + body + asm[end:]


def reuse_index(ir):
    # Diagnostic for this exact example. Both additions use the same two
    # unchanged locals. Keep the overflow and range checks. Change only
    # the right-hand store's GEP index to the earlier checked result.
    fn = re.search(r"^define [^\n]*rows\.rotate\$.*?\n}", ir, re.M | re.S)
    if not fn:
        raise ValueError("Cannot locate rotate")
    body = fn[0]
    pattern = r" = getelementptr inbounds double, ptr %slp_\d+, i64 (%r_\d+)"
    _, load, _, store = re.finditer(pattern, body)
    if (f"{load[1]} = extractvalue {{ i64, i1 }}" not in body
            or f"{store[1]} = add nuw i64" not in body):
        raise ValueError("Review checked index in this compiler build")
    pos = fn.start() + store.start(1)
    return ir[:pos] + load[1] + ir[pos + len(store[1]):]


def probe(blood, compilers, root, variant, source, sources_only):
    (root / "src/main.blood").write_text(source)
    ir = root / variant
    subprocess.run([blood, "build", "rows.main", "--release", "--emit", "ir", "-o", ir],
                   cwd=root, check=True, stdout=subprocess.DEVNULL)
    manifest = (ir / "MANIFEST.txt").read_text()
    flags = shlex.split(re.search("^cflags: (.*)$", manifest, re.M)[1])
    cc = re.search("^cc-path: (.*)$", manifest, re.M)[1]
    objects = []
    shards = []
    for src in sorted(ir.glob("*.ll")):
        if re.search(r"^define .*rows\.rotate\$", src.read_text(), re.M):
            shards.append(src)
        else:
            obj = src.with_suffix(".o")
            subprocess.run([cc, *flags, "-c", src, "-o", obj], check=True)
            objects.append(obj)
    shard, = shards
    if variant == "repeated" and not sources_only:
        patched = ir / "reuse.ll"
        patched.write_text(reuse_index(shard.read_text()))
        count(compilers, cc, flags, root, objects, "reuse", patched)
    count(compilers, cc, flags, root, objects, variant, shard)


def count(compilers, cc, flags, root, objects, variant, shard):
    ir = shard.parent
    obj = shard.with_suffix(".o")
    exe = ir / "probe"
    for clang in compilers:
        version = subprocess.check_output([clang, "--version"], text=True).splitlines()[0]
        asm = subprocess.check_output([clang, *flags, "-S", shard, "-o", "-"], text=True)
        subprocess.run([clang, "-x", "assembler", "-c", "-", "-o", obj],
                       input=instrument(asm), text=True, check=True)
        subprocess.run([cc, obj, *objects, root / "counts.c", "-lm", "-o", exe], check=True)
        for n in (127, 128, 256):
            p = subprocess.run([exe, str(n)], check=True, capture_output=True, text=True)
            packed, scalar = map(int, p.stderr.split())
            if 4*packed + scalar != n:
                raise ValueError("Unexpected lane count. Inspect the generated assembly.")
            print(f"{version}  {variant:8}  n={n}  packed={packed}  scalar={scalar}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blood", default=os.getenv("BLOOD", "blood"))
    parser.add_argument("--clang", nargs="+", default=["clang"])
    parser.add_argument("--sources-only", action="store_true",
                        help="Skip the compiler-specific IR edit when checking a later release")
    args = parser.parse_args()
    package, original, named = re.findall(r"```blood\n(.*?)\n```", Path(__file__).with_name("issue.md").read_text(), re.S)
    pattern = r"        let r = a\[n\+i\].*?a\[n\+i\] = s\*l\+c\*r"
    control, matches = re.subn(pattern, named, original, flags=re.S)
    if matches != 1:
        raise ValueError("The example changed. Check the control.")
    subprocess.run([args.blood, "--version"], check=True)
    with tempfile.TemporaryDirectory(prefix="blood-rows-") as tmp:
        path = Path(tmp)
        (path / "src").mkdir()
        (path / "package.blood").write_text(package)
        (path / "counts.c").write_text(COUNTERS)
        probe(args.blood, args.clang, path, "repeated", original, args.sources_only)
        probe(args.blood, args.clang, path, "named", control, args.sources_only)
