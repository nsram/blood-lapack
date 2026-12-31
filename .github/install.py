"""Install verified upstream archives in a fresh GitHub runner's temporary directory."""
import hashlib
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
import zipfile

VERSION = "0.0.28"
ARCHIVES = {
    "linux-x86_64": "6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b",
    "macos-arm64": "67037f4b13d6e8eacfd9f320dac2a02f9f6fe393263bed06d02ba281db2d9ee1",
    "windows-x86_64": "096ab95093b94792736121437f43f5eed7a240d14030196c126db79dd1f6aa0b",
}
OPENBLAS_SHA = "e9cb6134541f36c27346d5fc5995652f060fba227cebbbabcbda5a5a44d7c76b"


def install(repo, tag, name, digest, dest):
    url = f"https://github.com/{repo}/releases/download/{tag}/{name}"
    archive = dest.parent / name
    subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                    "--retry", "3", "--max-time", "300", url, "-o", archive], check=True)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            sys.exit(f"SHA-256 mismatch for {name}")
    print(f"Verified {name}  {digest}", flush=True)
    dest.mkdir()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(dest, filter="data")


def main(target):
    platform_name = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}[platform.system()]
    arch = platform.machine().lower().replace("amd64", "x86_64").replace("aarch64", "arm64")
    if target != f"{platform_name}-{arch}":
        sys.exit(f"Expected {target}, found {platform_name}-{arch}")
    if re.findall(r'toolchain:\s*"([^"]+)"', Path("workspace.blood").read_text()) != [VERSION]:
        sys.exit("Workspace and CI toolchain pins differ")
    temp = Path(os.environ["RUNNER_TEMP"])
    windows = platform_name == "windows"
    ext = "zip" if windows else "tar.gz"
    base = temp / "bl-toolchain"
    install("anomalyco/blood", f"v{VERSION}", f"blood-{VERSION}-{target}.{ext}", ARCHIVES[target], base)
    binary = base / "bin" / "blood.exe" if windows else base / "blood"
    subprocess.run([binary, "--version"], check=True)
    with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as f:
        print(binary.parent, file=f)
    if windows:
        install("OpenMathLib/OpenBLAS", "v0.3.34", "OpenBLAS-0.3.34-x64.zip",
                OPENBLAS_SHA, temp / "bl-openblas")


if __name__ == "__main__":
    main(sys.argv[1])
