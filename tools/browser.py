"""Execute the portable Blood contract in a blank local Chromium page. No network or Node."""
import argparse
import base64
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

JS = r"""async ({binary, sweep}) => {
    const module = await WebAssembly.compile(Uint8Array.from(atob(binary), c => c.charCodeAt(0)));
    const stdout = [], stderr = [];
    let instance, exitCode = 0;
    const exited = Symbol('exit');
    const api = {
        fd_write(fd, iov, count, ptr) {
            if (fd !== 1 && fd !== 2) return 8;
            const view = new DataView(instance.exports.memory.buffer);
            let written = 0;
            for (let i = 0; i < count; i++) {
                const start = view.getUint32(iov + 8*i, true);
                const n = view.getUint32(iov + 8*i + 4, true);
                const bytes = new Uint8Array(view.buffer, start, n);
                for (const b of bytes) (fd === 1 ? stdout : stderr).push(b);
                written += n;
            }
            view.setUint32(ptr, written, true);
            return 0;
        },
        proc_exit(rc) { exitCode = rc; throw exited; }
    };
    instance = await WebAssembly.instantiate(module, {wasi_snapshot_preview1:api});
    try { instance.exports._start(); } catch (e) { if (e !== exited) throw e; }
    const decode = a => new TextDecoder().decode(Uint8Array.from(a));
    if (exitCode !== 0 || stderr.length) throw Error("WASI status " + exitCode + " " + decode(stderr));
    return sweep ? JSON.parse(decode(stdout)) : decode(stdout).trim();
}"""

def run(browser, path, sweep, validator=None):
    raw = path.read_bytes()
    page = browser.new_page()
    result = page.evaluate(JS, {"binary": base64.b64encode(raw).decode(), "sweep": sweep})
    page.close()
    if validator:
        result = validator(result)
        if "compared" in result and "sweep" in result:
            result["sweep"].pop("cases")
            result["solve"].pop("cases")
        else:
            result.pop("cases")
    elif sweep:
        if result["factorizations"] != 744 or max(result["worst_fraction_f32"], result["worst_fraction_f64"]) > 1:
            raise RuntimeError(result)
    elif result != "PASS portable contract":
        raise RuntimeError(result)
    print(json.dumps(dict(chromium=browser.version, module=path.name, size_bytes=len(raw), result=result)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("contract", type=Path)
    parser.add_argument("sweep", type=Path, nargs="?")
    parser.add_argument("--lu", type=Path)
    parser.add_argument("--qr", type=Path)
    parser.add_argument("--svd", type=Path, nargs="+")
    parser.add_argument("--svd-fast", type=Path)
    parser.add_argument("--eigen", type=Path, nargs="+")
    parser.add_argument("--eigen-fast", type=Path)
    parser.add_argument("--refine", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--lu-panel", type=Path)
    parser.add_argument("--qr-panel", type=Path)
    parser.add_argument("--rank", type=Path, nargs="+")
    parser.add_argument("--eigen-compare", type=Path)
    args = parser.parse_args()
    with sync_playwright() as pw:
        chromium = pw.chromium.launch(headless=True, executable_path=os.environ.get("CHROMIUM_BIN"))
        run(chromium, args.contract, False)
        if args.sweep:
            run(chromium, args.sweep, True)
        if args.lu:
            import verify
            run(chromium, args.lu, True, verify.lu_result)
        if args.qr:
            import verify
            run(chromium, args.qr, True, verify.qr_result)
        if args.svd:
            import svd
            for path in args.svd:
                run(chromium, path, True, svd.validate)
        if args.svd_fast:
            import svd
            run(chromium, args.svd_fast, True, svd.validate_fast)
        if args.eigen:
            import eigen
            for path in args.eigen:
                run(chromium, path, True, eigen.validate)
        if args.eigen_fast:
            import eigen
            run(chromium, args.eigen_fast, True, eigen.validate_fast)
        if args.rank:
            import rank
            for path in args.rank:
                run(chromium, path, True, rank.validate)
        if args.refine:
            import refine
            run(chromium, args.refine, True, refine.validate)
        if args.panel:
            import verify
            run(chromium, args.panel, True, verify.panel_result)
        if args.lu_panel:
            import verify
            run(chromium, args.lu_panel, True, verify.lu_panel_result)
        if args.qr_panel:
            import verify
            run(chromium, args.qr_panel, True, verify.qr_panel_result)
        if args.eigen_compare:
            import eigen
            run(chromium, args.eigen_compare, True, eigen.comparison)
        chromium.close()
