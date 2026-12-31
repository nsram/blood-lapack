# Repeating `a[n+i]` makes a generated SIMD loop unreachable on Linux x86-64

While tuning a symmetric eigensolver in [blood-lapack](https://github.com/nsram/blood-lapack/tree/e9828b1f8c63f78453cad4ea085d039899bc9f81/experiments/eigen), I found a performance issue that reduces to a rotation of two adjacent, disjoint rows. Both versions give the correct answers. Reusing a local index lets the generated vector loop run. Writing the same index expression twice sends every tested call down the scalar path.

Could Blood reuse an already checked index for a subsequent store when the operands have not changed? The extra runtime test appears during LLVM optimization. The experiment below isolates a possible improvement in Blood's emitted IR.

## Standalone reproduction

Create these two files in an empty directory. Only Blood and Clang are needed.

`package.blood`

```blood
Package {
    name: "rows"
    src: "src"
    entry: "rows.main"
}
```

`src/main.blood`

```blood
namespace rows

@inline(never)
priv fn rotate(mut a: [f64],n: u64,c: f64,s: f64) {
    for i in 0..n {
        let l = a[i]
        let r = a[n+i]
        a[i] = c*l-s*r
        a[n+i] = s*l+c*r
    }
}

pub fn main() {
    let args = provide { std.sys.SystemEnv } { std.os.args() }
    let n = std.num.parse_u64(args[0]) ?? 0u64
    assert n>2 && n<1024
    let a = Vec.filled<f64>(2*n,1.0)
    rotate(mut a,n,0.8,0.6)
    for i in 0..n {
        assert (a[i]-0.2).abs()<1e-14
        assert (a[n+i]-1.4).abs()<1e-14
    }
}
```

Run in Bash on Linux x86-64 with Clang 19.1.7 on PATH.

```bash
set -eu
blood build rows.main --release -o demo
./demo 128
blood build rows.main --release --emit ir -o ir
read -ra flags <<< "$(sed -n 's/^cflags: //p' ir/MANIFEST.txt)"
shard=$(grep -l '^define .*rows\.rotate\$' ir/[0-9]*.ll)
clang "${flags[@]}" -S -emit-llvm "$shard" -o opt.ll
sed -n '/^define .*rows\.rotate\$/,/^}/p' opt.ll | grep -E 'icmp u(lt|gt) ptr|conflict|vector.body:'
```

For the control, keep `let l = a[i]`, replace the next three lines with the following four, and rerun in a fresh directory.

```blood
        let k = n+i
        let r = a[k]
        a[i] = c*l-s*r
        a[k] = s*l+c*r
```

## Observed behavior

With `a.len() == 2*n`, the rows cover `[0,n)` and `[n,2*n)`. Clang 19 emits a vector body for both versions. Only the repeated expression has this extra condition in the optimized IR.

```llvm
  %bound08 = icmp ult ptr %scevgep3, %scevgep4
  %conflict.rdx = or i1 %found.conflict, %bound08
  br i1 %conflict.rdx, label %bb_2.preheader14, label %vector.ph
```

Here `%scevgep3` points to the start of the second row and `%scevgep4` points one past its end. For this input the extra condition is always true. The branch goes to the scalar loop even though the usual two-range overlap test is false.

In Blood's original IR the load uses the result of `llvm.uadd.with.overflow.i64`. The store recomputes the same index with `add nuw`. In a separate copy I changed **only the store's address calculation** to reuse the checked index. The overflow and bounds checks stayed in place. That produced the same vector work as `let k = n+i`.

## Execution counts

I counted executed four-lane and scalar subtraction instructions inside `rotate`. Each pair needs one subtraction. At n = 128, both Blood 0.0.28 (`#de7e0ab5`) and 0.0.29 (`#60aab0c7`) gave these counts using the release manifest flags, including `-O3 -march=x86-64-v3 -ffp-contract=off`.

| Clang | Repeated index | Named index | Reused index in IR |
|---|---:|---:|---:|
| 19.1.7 | 0 packed, 128 scalar | 31 packed, 4 scalar | 31 packed, 4 scalar |
| 21.1.8 | 0 packed, 128 scalar | 30 packed, 8 scalar | 30 packed, 8 scalar |
| 23.1.8 | 0 packed, 128 scalar | 30 packed, 8 scalar | 30 packed, 8 scalar |

The repeated form also ran entirely scalar at 127 and 256. All output assertions passed. The optional [counter script](https://github.com/nsram/blood-lapack/blob/main/experiments/simd/repro/check.py) reads these snippets and instruments separate builds. Run `python3 experiments/simd/repro/check.py --sources-only` from the repo root to compare the two Blood sources without modifying IR. Omit the flag to include the IR control. The original [solver control](https://github.com/nsram/blood-lapack/blob/e9828b1f8c63f78453cad4ea085d039899bc9f81/experiments/eigen/controls.py) and [execution counters](https://github.com/nsram/blood-lapack/blob/e9828b1f8c63f78453cad4ea085d039899bc9f81/experiments/eigen/lanes.py) show why this matters in a larger calculation.
