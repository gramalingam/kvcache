"""Download-free orchestration and checkout-safety tests (stdlib only)."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import demo
import fetch_sources as fetch


class CheckoutTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".artifacts").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".artifacts")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.origin = self.root / "origin"
        self.origin.mkdir()
        fetch.git("init", "--quiet", str(self.origin))
        (self.origin / "file").write_text("original", encoding="utf-8")
        fetch.git("add", "file", cwd=self.origin)
        fetch.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                  "commit", "--quiet", "-m", "fixture", cwd=self.origin)
        self.spec = {"url": str(self.origin), "revision": fetch.git("rev-parse", "HEAD", cwd=self.origin)}
        self.deps = self.root / "deps"
        self.deps.mkdir()
        self.checkout = self.deps / "fixture"

    def fetched(self):
        with contextlib.redirect_stdout(io.StringIO()):
            fetch.fetch("fixture", self.spec, self.deps)

    def test_exact_detached_fetch_and_idempotence(self):
        self.fetched()
        fetch.verify(self.checkout, self.spec)
        self.assertEqual(fetch.git("rev-parse", "--abbrev-ref", "HEAD", cwd=self.checkout), "HEAD")
        with patch.object(fetch, "git", wraps=fetch.git) as commands:
            self.fetched()
        self.assertTrue(all(call.args[0] in ("rev-parse", "remote", "status") for call in commands.call_args_list))

    def test_tracked_edit_is_preserved(self):
        self.fetched()
        path = self.checkout / "file"
        path.write_text("user changes", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "dirty"):
            self.fetched()
        self.assertEqual(path.read_text(encoding="utf-8"), "user changes")

    def test_untracked_file_is_preserved(self):
        self.fetched()
        path = self.checkout / "notes"
        path.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "dirty"):
            self.fetched()
        self.assertEqual(path.read_text(encoding="utf-8"), "keep")

    def test_wrong_origin_rejected_without_mutation(self):
        self.fetched()
        fetch.git("remote", "set-url", "origin", "https://example.invalid/repo", cwd=self.checkout)
        with self.assertRaisesRegex(ValueError, "origin"):
            self.fetched()
        self.assertEqual(fetch.git("remote", "get-url", "origin", cwd=self.checkout), "https://example.invalid/repo")

    def test_wrong_revision_rejected(self):
        self.fetched()
        with self.assertRaisesRegex(ValueError, "Revision"):
            fetch.verify(self.checkout, {**self.spec, "revision": "0" * 40})

    def test_nonrepository_not_overwritten(self):
        self.checkout.mkdir()
        (self.checkout / "keep").touch()
        with self.assertRaisesRegex(ValueError, "standalone"):
            self.fetched()
        self.assertTrue((self.checkout / "keep").exists())

    def test_failure_leaves_no_destination_or_temporary_checkout(self):
        with self.assertRaisesRegex(RuntimeError, "failed"):
            fetch.fetch("fixture", {**self.spec, "revision": "0" * 40}, self.deps)
        self.assertEqual(list(self.deps.iterdir()), [])

    def test_linked_checkout_rejected(self):
        self.fetched()
        with patch.object(fetch, "is_link", return_value=True):
            with self.assertRaisesRegex(ValueError, "standalone"):
                fetch.verify(self.checkout, self.spec)

    @unittest.skipUnless(sys.platform == "win32", "Windows junction safety")
    def test_actual_junction_rejected_without_touching_target(self):
        junction = self.deps / "linked"
        subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(self.origin)],
                       check=True, stdout=subprocess.DEVNULL)
        try:
            self.assertTrue(fetch.is_link(junction))
            with self.assertRaisesRegex(ValueError, "standalone"):
                fetch.fetch("linked", self.spec, self.deps)
            self.assertEqual((self.origin / "file").read_text(encoding="utf-8"), "original")
        finally:
            junction.rmdir()


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".artifacts").mkdir(exist_ok=True)

    def test_lock_contract(self):
        lock = fetch.load_lock()
        self.assertEqual(set(lock), {"onnx", "onnxruntime", "mobius"})
        self.assertTrue(all(spec["branch"] for spec in lock.values()))
        pin = ROOT / ".deps" / "onnxruntime" / "cmake" / "kvcache_onnx_revision.txt"
        if pin.exists():
            self.assertEqual(pin.read_text().strip(), lock["onnx"]["revision"])

    def test_reference_hashes_and_stale_receipt(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
            artifacts = Path(temporary)
            with patch.object(demo, "ARTIFACTS", artifacts):
                expected = fetch.load_lock()["onnx"]["reference_wheel_sha256"]
                self.assertEqual(demo.allowed_hashes("onnx"), {expected})
                record = {"revision": "0" * 40, "sha256": "1" * 64}
                (artifacts / "onnx-build.json").write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "Stale"):
                    demo.allowed_hashes("onnx")

    def test_stock_distribution_rejected(self):
        with patch.object(demo.importlib.metadata, "distribution") as distribution:
            distribution.return_value.read_text.return_value = None
            with self.assertRaisesRegex(RuntimeError, "provenance"):
                demo.check_distribution("onnxruntime")

    def test_unrecognized_wheel_provenance_rejected(self):
        with patch.object(demo.importlib.metadata, "distribution") as distribution:
            distribution.return_value.read_text.return_value = json.dumps(
                {"archive_info": {"hashes": {"sha256": "0" * 64}}})
            with self.assertRaisesRegex(RuntimeError, "not a reference"):
                demo.check_distribution("onnxruntime")

    def test_reference_wheel_reports_executable_revision(self):
        spec = fetch.load_lock()["onnxruntime"]
        record = {"archive_info": {"hashes": {"sha256": spec["reference_wheel_sha256"]}}}
        with patch.object(demo.importlib.metadata, "distribution") as distribution:
            distribution.return_value.read_text.return_value = json.dumps(record)
            identity = demo.check_distribution("onnxruntime")
        self.assertEqual(identity["source_revision"], spec["executable_revision"])

    def test_built_wheel_reports_build_revision(self):
        spec = fetch.load_lock()["onnxruntime"]
        digest = "1" * 64
        record = {"archive_info": {"hashes": {"sha256": digest}}}
        with tempfile.TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
            artifacts = Path(temporary)
            (artifacts / "onnxruntime-build.json").write_text(json.dumps(
                {"revision": spec["revision"], "sha256": digest}), encoding="utf-8")
            with patch.object(demo, "ARTIFACTS", artifacts), \
                    patch.object(demo.importlib.metadata, "distribution") as distribution:
                distribution.return_value.read_text.return_value = json.dumps(record)
                identity = demo.check_distribution("onnxruntime")
        self.assertEqual(identity["source_revision"], spec["revision"])

    def test_bad_wheel_fails_before_pip(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
            wheel = Path(temporary) / "stock.whl"
            wheel.write_bytes(b"not the custom runtime")
            with patch.object(demo, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "Unrecognized"):
                    demo.install(wheel, wheel)
                run.assert_not_called()

    def test_failed_synthetic_does_not_leave_success_report(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
            artifacts = Path(temporary)
            report = artifacts / "synthetic-results.json"
            report.write_text('{"result":"passed"}', encoding="utf-8")
            with patch.object(demo, "ARTIFACTS", artifacts), patch.object(demo, "doctor", return_value={}), \
                    patch.object(demo, "run", side_effect=subprocess.CalledProcessError(1, "smoke")):
                with self.assertRaises(subprocess.CalledProcessError):
                    demo.synthetic()
            self.assertFalse(report.exists())

    def test_model_dispatch_and_current_provenance(self):
        identity = {name: {"wheel_sha256": name + "-actual", "version": "test",
                           "source_revision": name + "-actual-revision"}
                    for name in ("onnx", "onnxruntime")}
        with tempfile.TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
            directory = Path(temporary)
            for name in ("model.onnx", "model.kv_cache.onnx", "model.onnx.data", "config.json"):
                (directory / name).touch()
            def write_report(*args, **kwargs):
                (directory / "run_results.json").write_text('{"onnx": {}, "runtime": {}}', encoding="utf-8")
            with patch.object(demo, "doctor", return_value=identity), \
                    patch.object(demo, "run", side_effect=write_report) as run:
                demo.model("compare", "google/gemma-3-270m", directory)
            command = run.call_args.args
            self.assertEqual(command[-2:], ("--prefill-chunks", "500,24,3"))
            self.assertEqual(run.call_args.kwargs["env"]["ALLOW_RELEASED_ONNX_OPSET_ONLY"], "0")
            report = json.loads((directory / "run_results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["runtime"]["wheel_sha256"], "onnxruntime-actual")
            self.assertEqual(report["runtime"]["source_revision"], "onnxruntime-actual-revision")
            self.assertEqual(report["standalone"]["sources"], fetch.load_lock())

    def test_qwen_dispatch_and_exports_use_pinned_scripts(self):
        for action, model in (("compare", "Qwen/Qwen3-0.6B"),
                              ("export", "Qwen/Qwen3-0.6B"),
                              ("export", "google/gemma-3-270m")):
            with self.subTest(action=action, model=model), \
                    tempfile.TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
                directory = Path(temporary)
                if action == "compare":
                    for name in ("model.onnx", "model.kv_cache.onnx", "model.onnx.data", "config.json"):
                        (directory / name).touch()
                # Stop at subprocess dispatch so no model dependencies are imported.
                with patch.object(demo, "doctor", return_value={}), \
                        patch.object(demo, "run", side_effect=RuntimeError("dispatch")) as run:
                    with self.assertRaisesRegex(RuntimeError, "dispatch"):
                        demo.model(action, model, directory)
                script = "run_example.py" if action == "compare" else "build_model.py"
                self.assertEqual(run.call_args.args[1], demo.DEPS / "mobius" / "examples" / "kvcache" / script)
                flag = "--model-dir" if action == "compare" else "--output-dir"
                self.assertEqual(run.call_args.args[2:], ("--model", model, flag, directory))

    def test_export_refuses_existing_artifacts(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
            directory = Path(temporary)
            (directory / "keep").touch()
            with patch.object(demo, "doctor", return_value={}), patch.object(demo, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "empty"):
                    demo.model("export", "Qwen/Qwen3-0.6B", directory)
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
