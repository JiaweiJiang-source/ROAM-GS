"""CLI contracts shared by the README examples and the O300 helper."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import parse_args


class Registration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.spec = json.loads((ROOT / "configs/scenes/hm824.json").read_text())
        asset = self.root / self.spec["scene"]["mesh_path"]
        asset.parent.mkdir()
        asset.touch()
        self.config = self.root / "scene.json"
        self.output = self.root / "run"

    def cli(self, *extra):
        self.config.write_text(json.dumps(self.spec))
        return [str(ROOT / "run.py"), "--scene-config", str(self.config),
                "--data-root", str(self.root), "--output", str(self.output), *extra]

    def assert_invalid(self, message, *extra):
        proc = subprocess.run([sys.executable, *self.cli("--check-data", *extra)],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn(message, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertFalse(self.output.exists())

    def test_nonfinite_pose_and_boolean_seed(self):
        for key, value in (("yaw", float("nan")), ("pitch", float("inf")), ("x", True)):
            with self.subTest(key=key):
                pose = self.spec["initial_pose"]
                old = pose[key]
                pose[key] = value
                self.assert_invalid("initial_pose." + key)
                pose[key] = old
        self.spec["seed"] = True
        self.assert_invalid("uint32 seed")

    def test_replica_registration_errors_are_actionable(self):
        self.spec["source_protocol"] = "replica10"
        self.assert_invalid("requires a stage")
        self.spec.update(stage={}, replica_planner="full", registered_checkpoints=[-1])
        self.assert_invalid("registered_checkpoints")

    def test_checkpoint_override_includes_final_view_once(self):
        with patch.object(sys, "argv", self.cli("--checkpoints", "55", "25", "25")):
            _, settings = parse_args()
        self.assertEqual(settings["checkpoints"], [25, 55, 300])
        self.assertEqual((settings["mode"], settings["seed"]), ("room-route", 23))
        self.assertFalse(self.output.exists())

    def test_default_matches_o300(self):
        direct = [
            sys.executable, str(ROOT / "run.py"), "--scene", "hm824",
            "--data-root", str(self.root), "--output", str(self.output), "--check-data",
        ]
        helper = [
            "bash", str(ROOT / "scripts/o300.sh"), "hm824", str(self.root),
            str(self.output), "--check-data",
        ]
        cfg = json.loads(subprocess.check_output(direct))
        self.assertEqual(cfg["mode"], "room-route")
        self.assertEqual((cfg["views"], cfg["seed"], cfg["optimizer_steps"]), (300, 23, 10))
        self.assertEqual(cfg["checkpoints"], list(range(25, 301, 25)))
        self.assertEqual(json.loads(subprocess.check_output(helper)), cfg)
        self.assertFalse(self.output.exists())

    def test_public_launcher_has_no_planner_selector(self):
        help_text = subprocess.check_output([sys.executable, str(ROOT / "run.py"), "--help"], text=True)
        for option, value in (
            ("--mode", "room-route"), ("--protocol", "legacy20"), ("--variant", "no_surface_memory")
        ):
            with self.subTest(option=option):
                self.assertNotIn(option, help_text)
                self.assert_invalid("unrecognized arguments", option, value)
        self.assertFalse(self.output.exists())

    def test_inferred_roots_and_protocols(self):
        import run

        for prefix, folder, protocol in (
            ("hm", "hm3d/val", "paper10"),
            ("hssd", "hssd", "paper10"),
            ("replica-", "replica", "replica10"),
        ):
            path = next((ROOT / "configs/scenes").glob(prefix + "*.json"))
            spec = json.loads(path.read_text())
            scene = spec["scene"]
            data = self.root / "data" / folder
            assets = [scene["mesh_path"], scene.get("scene_dataset_config")]
            for key in ("render_asset", "semantic_descriptor_filename", "semantic_asset", "nav_asset"):
                assets.append(spec.get("stage", {}).get(key))
            for rel in assets:
                if rel:
                    asset = data / rel
                    asset.parent.mkdir(parents=True, exist_ok=True)
                    asset.touch()
            command = [str(ROOT / "run.py"), "--scene-config", str(path), "--output", str(self.output)]
            with self.subTest(dataset=prefix), patch.object(run, "DATA_HOME", self.root / "data"):
                with patch.object(sys, "argv", command):
                    args, cfg = parse_args()
                self.assertFalse(hasattr(args, "mode"))
                self.assertEqual(cfg["protocol"], protocol)
                self.assertEqual(cfg["scene"]["mesh_path"], str((data / scene["mesh_path"]).resolve()))
                self.assertEqual(cfg["views"], spec.get("registered_views", 300))

    def test_custom_capture_budgets_agree(self):
        for views in (1, 37, 100, 253, 501, 1001):
            with self.subTest(views=views):
                direct = [
                    sys.executable, str(ROOT / "run.py"), "--scene", "hm824",
                    "--data-root", str(self.root), "--output", str(self.output),
                ]
                helper = [
                    "bash", str(ROOT / "scripts/o300.sh"), "hm824",
                    str(self.root), str(self.output),
                ]
                extra = ["--views", str(views), "--check-data"]
                cfg = json.loads(subprocess.check_output(direct + extra))
                self.assertEqual(cfg, json.loads(subprocess.check_output(helper + extra)))
                self.assertEqual(cfg["views"], views)
                self.assertEqual(cfg["checkpoints"][-1], views)
                self.assertEqual(cfg["seed"], 23)
                self.assertFalse(self.output.exists())
        self.assert_invalid("positive", "--views", "0")

    def test_long_run_retains_paper_checkpoints(self):
        with patch.object(sys, "argv", self.cli("--views", "500")):
            _, settings = parse_args()
        self.assertEqual(settings["mode"], "room-route")
        self.assertEqual(settings["checkpoints"], [100, 300, 500])

    def test_o300_passes_device_limit_and_rejects_unknown_options(self):
        command = [
            "bash", str(ROOT / "scripts/o300.sh"), "hm824", str(self.root),
            str(self.output), "--check-data",
        ]
        cfg = json.loads(subprocess.check_output(command + ["--gpu-memory-fraction", "0.4"]))
        self.assertEqual(cfg["gpu_memory_fraction"], 0.4)
        for extra in (["--views"], ["--mode"], ["--mode", "room-route"], ["--gpu-memory-fraction"]):
            with self.subTest(extra=extra):
                proc = subprocess.run(command + extra, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 2)
                self.assertIn("Usage:", proc.stderr)
        self.assertFalse(self.output.exists())

    def test_check_data_reports_ablation_without_creating_output(self):
        cmd = self.cli("--variant", "no_surface_memory", "--check-data")
        cmd[0] = str(ROOT / "tools/run_experiment.py")
        settings = json.loads(subprocess.check_output([sys.executable, *cmd]))
        self.assertEqual(settings["variant"], "no_surface_memory")
        self.assertEqual(settings["mode"], "reference")
        self.assertFalse(self.output.exists())

    def test_existing_run_is_preserved(self):
        self.output.mkdir()
        marker = self.output / "marker"
        marker.write_text("untouched")
        proc = subprocess.run([sys.executable, *self.cli()], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("already exists", proc.stderr)
        self.assertEqual(marker.read_text(), "untouched")
