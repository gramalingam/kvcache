"""Fetch immutable dependency revisions without touching existing checkouts."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def is_link(path):
    return path.is_symlink() or path.is_junction()


def git(*args, cwd=None):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=cwd, text=True, stderr=subprocess.STDOUT
        ).strip()
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{error.output}") from error


def load_lock():
    lock = json.loads((ROOT / "sources.lock.json").read_text(encoding="utf-8"))
    if set(lock) != {"onnx", "onnxruntime", "mobius"}:
        raise ValueError("Unexpected dependency names")
    for spec in lock.values():
        if not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
            raise ValueError("Dependency revision must be an immutable SHA-1")
        if not spec["url"].startswith("https://github.com/"):
            raise ValueError("Dependency URL must use GitHub HTTPS")
    return lock


def verify(path, spec):
    if is_link(path) or not (path / ".git").is_dir():
        raise ValueError(f"Not an owned standalone dependency checkout: {path}")
    if git("rev-parse", "--show-toplevel", cwd=path) != str(path.resolve()).replace("\\", "/"):
        raise ValueError(f"Unexpected checkout root: {path}")
    if git("remote", "get-url", "origin", cwd=path) != spec["url"]:
        raise ValueError(f"Unexpected origin: {path}")
    if git("rev-parse", "HEAD", cwd=path) != spec["revision"]:
        raise ValueError(f"Revision mismatch: {path}")
    if git("status", "--porcelain", "--untracked-files=all", cwd=path):
        raise ValueError(f"Dependency is dirty; refusing to alter it: {path}")


def fetch(name, spec, deps):
    destination = deps / name
    if destination.exists() or is_link(destination):
        verify(destination, spec)
        print(f"{name}: verified {spec['revision']}")
        return
    # Only a newly created temporary directory can be removed on failure.
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=deps) as temporary:
        checkout = Path(temporary) / "checkout"
        checkout.mkdir()
        git("init", "--quiet", str(checkout))
        git("remote", "add", "origin", spec["url"], cwd=checkout)
        git("fetch", "--quiet", "--depth=1", "origin", spec["revision"], cwd=checkout)
        git("checkout", "--quiet", "--detach", spec["revision"], cwd=checkout)
        verify(checkout, spec)
        checkout.rename(destination)
    print(f"{name}: fetched {spec['revision']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify only; never fetch")
    args = parser.parse_args()
    deps = ROOT / ".deps"
    if is_link(deps):
        raise ValueError("Refusing symlinked dependency directory")
    deps.mkdir(exist_ok=True)
    for name, spec in load_lock().items():
        if args.check:
            verify(deps / name, spec)
            print(f"{name}: verified {spec['revision']}")
        else:
            fetch(name, spec, deps)


if __name__ == "__main__":
    main()
