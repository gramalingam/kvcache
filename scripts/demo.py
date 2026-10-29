"""Windows CPU demonstration commands; never substitute released ONNX/ORT."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from fetch_sources import ROOT, is_link, load_lock, verify

ARTIFACTS = ROOT / ".artifacts"
DEPS = ROOT / ".deps"


def run(*args, cwd=ROOT, env=None):
    print("+", subprocess.list2cmdline([str(arg) for arg in args]), flush=True)
    subprocess.run([str(arg) for arg in args], cwd=cwd, env=env, check=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def check_sources():
    if is_link(DEPS):
        raise ValueError("Refusing linked dependency directory")
    for name, spec in load_lock().items():
        verify(DEPS / name, spec)


def check_platform():
    if (sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64")
            or sys.version_info[:2] != (3, 13) or platform.python_implementation() != "CPython"):
        raise RuntimeError("Only Windows x64 CPython 3.13 is verified for this workflow")
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Use a dedicated virtual environment, not the global interpreter")


def allowed_hashes(name):
    spec = load_lock()[name]
    hashes = {spec["reference_wheel_sha256"]}
    receipt = ARTIFACTS / f"{name}-build.json"
    if receipt.exists():
        record = json.loads(receipt.read_text(encoding="utf-8"))
        if record["revision"] != spec["revision"]:
            raise RuntimeError(f"Stale {name} build receipt; rebuild at the lock revision")
        hashes.add(record["sha256"])
    return hashes


def check_distribution(name):
    dist = importlib.metadata.distribution(name)
    direct_url = dist.read_text("direct_url.json")
    if direct_url is None:
        raise RuntimeError(f"{name} has no local-wheel provenance; run the install command")
    record = json.loads(direct_url)
    installed_hash = record.get("archive_info", {}).get("hashes", {}).get("sha256")
    if installed_hash not in allowed_hashes(name):
        raise RuntimeError(f"{name} wheel is not a reference artifact or a recorded pinned build")
    spec = load_lock()[name]
    revision = (spec.get("executable_revision", spec["revision"])
                if installed_hash == spec["reference_wheel_sha256"] else spec["revision"])
    return {"version": dist.version, "wheel_sha256": installed_hash, "source_revision": revision}


def doctor():
    check_platform()
    versions = {name: check_distribution(name) for name in ("onnx", "onnxruntime")}
    import onnx
    import onnxruntime as ort

    for name, module in (("onnx", onnx), ("onnxruntime", ort)):
        installed_init = importlib.metadata.distribution(name).locate_file(f"{name}/__init__.py")
        if not Path(module.__file__).samefile(installed_init):
            raise RuntimeError(f"{name} import is shadowed outside its verified installation")
    if not hasattr(onnx.TypeProto(), "kv_cache_type") or not hasattr(onnx.helper, "make_kv_cache_type"):
        raise RuntimeError("Experimental ONNX kv_cache type is missing")
    if onnx.defs.get_schema("AttentionWithCache", 29).since_version != 29:
        raise RuntimeError("Experimental ONNX AttentionWithCache schema is missing")
    if not hasattr(ort.OrtValue, "kv_cache"):
        raise RuntimeError("Experimental native ORT cache factory is missing")
    cache = ort.OrtValue.kv_cache(1, 1, 2, 3, backend="paged", page_size=2)
    if cache.kv_cache_describe() != {"computed_tokens": 0, "retained_begin": 0, "backend": "paged"}:
        raise RuntimeError("Unexpected native cache state")
    versions["python"] = sys.version
    print(json.dumps(versions, indent=2))
    return versions


def save_build(name, wheel_dir):
    wheels = list(wheel_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected exactly one newly built wheel in {wheel_dir}")
    record = {"revision": load_lock()[name]["revision"],
              "wheel": str(wheels[0]), "sha256": sha256(wheels[0])}
    (ARTIFACTS / f"{name}-build.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


def new_wheel_dir(name):
    directory = ARTIFACTS / "wheels" / name
    if directory.exists():
        raise RuntimeError(f"Build output already exists; preserve it and use a clean worktree: {directory}")
    directory.mkdir(parents=True)
    return directory


def build_onnx():
    wheel_dir = new_wheel_dir("onnx")
    source = ARTIFACTS / "onnx-source"
    if source.exists():
        raise RuntimeError(f"Build source already exists: {source}")
    run("git", "clone", "--no-hardlinks", "--no-checkout", DEPS / "onnx", source)
    run("git", "checkout", "--detach", load_lock()["onnx"]["revision"], cwd=source)
    run(sys.executable, "-m", "pip", "wheel", source, "--no-deps", "--wheel-dir", wheel_dir,
        f"--config-settings=build-dir={ARTIFACTS / 'onnx-native'}",
        "--config-settings=cmake.define.ONNX_BUILD_CUSTOM_PROTOBUF=ON",
        "--config-settings=cmake.define.FETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER",
        "--config-settings=cmake.define.CMAKE_CONFIGURATION_TYPES=Release",
        "--config-settings=cmake.define.CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL")
    save_build("onnx", wheel_dir)


def build_ort():
    wheel_dir = new_wheel_dir("onnxruntime")
    source = DEPS / "onnxruntime"
    expected = (source / "cmake" / "kvcache_onnx_revision.txt").read_text().strip()
    if expected != load_lock()["onnx"]["revision"]:
        raise RuntimeError("Runtime's ONNX pin differs from sources.lock.json")
    build = ARTIFACTS / "ort-native"
    run(sys.executable, source / "tools" / "kvcache" / "build.py",
        "--onnx-source", DEPS / "onnx", "--build-dir", build, "--parallel", "2")
    import shutil

    output = build / "Release" / "Release"
    run(output / "onnxruntime_kvcache_test.exe", "--gtest_filter=KVCacheTest.*", cwd=output)
    wheels = list((output / "dist").glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected exactly one runtime wheel under {output / 'dist'}")
    shutil.copy2(wheels[0], wheel_dir / wheels[0].name)
    save_build("onnxruntime", wheel_dir)


def install(onnx_wheel, ort_wheel):
    wheels = {"onnx": onnx_wheel.resolve(), "onnxruntime": ort_wheel.resolve()}
    for name, wheel in wheels.items():
        if wheel.suffix != ".whl" or sha256(wheel) not in allowed_hashes(name):
            raise RuntimeError(f"Unrecognized {name} wheel: {wheel}")
    run(sys.executable, "-m", "pip", "install", "--force-reinstall", *wheels.values())
    doctor()
    # Optional Mobius dependencies must resolve these exact local wheels too.
    constraints = "\n".join(f"{name} @ {wheel.as_uri()}" for name, wheel in wheels.items()) + "\n"
    (ARTIFACTS / "constraints.txt").write_text(constraints, encoding="utf-8")


def synthetic():
    report_path = ARTIFACTS / "synthetic-results.json"
    report_path.unlink(missing_ok=True)
    identity = doctor()
    env = dict(os.environ, ALLOW_RELEASED_ONNX_OPSET_ONLY="0")
    run(sys.executable, DEPS / "onnxruntime" / "tools" / "kvcache" / "smoke_test.py", env=env)
    report = {"identity": identity, "sources": load_lock(), "result": "passed",
              "command": "pinned ORT tools/kvcache/smoke_test.py",
              "coverage": "dense reference; chunks 3,7,1,2; windows 0,1,4; eight backend/window cases; Swish"}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def mobius_install():
    doctor()
    constraints = ARTIFACTS / "constraints.txt"
    if not constraints.exists():
        raise RuntimeError("Run install with explicit wheels first")
    run(sys.executable, "-m", "pip", "install", "--constraint", constraints,
        "-e", str(DEPS / "mobius"))
    doctor()


def model(action, model_name, directory):
    identity = doctor()
    script = "build_model.py" if action == "export" else "run_example.py"
    directory = directory.resolve()
    if action == "export" and directory.exists() and any(directory.iterdir()):
        raise RuntimeError(f"Export requires a new or empty model directory: {directory}")
    if action == "compare":
        for filename in ("model.onnx", "model.kv_cache.onnx", "model.onnx.data", "config.json"):
            if not (directory / filename).is_file():
                raise FileNotFoundError(f"Missing {directory / filename}; export the model first")
    args = ["--model", model_name, "--output-dir" if action == "export" else "--model-dir", directory]
    if action == "compare" and model_name == "google/gemma-3-270m":
        args += ["--prefill-chunks", "500,24,3"]
    report_path = directory / "run_results.json"
    if action == "compare":
        report_path.unlink(missing_ok=True)
    run(sys.executable, DEPS / "mobius" / "examples" / "kvcache" / script, *args,
        env=dict(os.environ, ALLOW_RELEASED_ONNX_OPSET_ONLY="0"))
    if action == "compare":
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for package, field in (("onnx", "onnx"), ("onnxruntime", "runtime")):
            report[field]["wheel_sha256"] = identity[package]["wheel_sha256"]
            report[field]["source_revision"] = identity[package]["source_revision"]
        report["standalone"] = {
            "identity": identity, "sources": load_lock(),
            "provenance_note": "Wheel hashes replaced with verified installed-wheel provenance, not Mobius reference constants",
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("build-onnx", "build-ort", "doctor", "synthetic", "install-mobius"):
        commands.add_parser(command)
    installer = commands.add_parser("install")
    installer.add_argument("--onnx-wheel", required=True, type=Path)
    installer.add_argument("--ort-wheel", required=True, type=Path)
    for command in ("export", "compare"):
        model_parser = commands.add_parser(command)
        model_parser.add_argument("--model", required=True, choices=("Qwen/Qwen3-0.6B", "google/gemma-3-270m"))
        model_parser.add_argument("--model-dir", required=True, type=Path)
    args = parser.parse_args()
    check_platform()
    check_sources()
    if is_link(ARTIFACTS):
        raise ValueError("Refusing linked artifacts directory")
    ARTIFACTS.mkdir(exist_ok=True)
    if args.command == "install":
        install(args.onnx_wheel, args.ort_wheel)
    elif args.command in ("export", "compare"):
        model(args.command, args.model, args.model_dir)
    else:
        {"build-onnx": build_onnx, "build-ort": build_ort, "doctor": doctor,
         "synthetic": synthetic, "install-mobius": mobius_install}[args.command]()


if __name__ == "__main__":
    main()
