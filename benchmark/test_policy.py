"""Observation, action, isolation and negative-control tests. No task demonstrations."""

import ast
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from main import policy

from .evaluate import binom_lower_95, validate_splits
from .generate import generate
from .scene import Scene, run
from .unpack import unpack

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "main.py"
TRIALS = ROOT / "trials"


def examples():
    first = {}
    with (TRIALS / "train.jsonl").open() as data:
        for row in map(json.loads, data):
            first.setdefault(row["task"], row)
    return first


# Run in an isolated interpreter with a copy of main.py and the recorded pixels.
# No simulator, callbacks, row, seed, task labels or reference commands.
PLAYBACK = """
import hashlib, sys
from pathlib import Path
import numpy as np
ns={}
exec(Path('main.py').read_bytes(),ns)
agent=ns['policy']()
reply=None
digest=hashlib.sha256()
while True:
    try: item=agent.send(reply)
    except StopIteration: break
    if type(item) is int:
        digest.update(bytes([item]))
        reply=np.frombuffer(sys.stdin.buffer.read(240*320*3),dtype='uint8').reshape(240,320,3)
    else:
        digest.update(item.tobytes())
        reply=None
assert not sys.stdin.buffer.read(1)
print(digest.hexdigest())
"""


class CameraPolicy(unittest.TestCase):
    def test_complete_source(self):
        data = SOURCE.read_bytes()
        source = unpack(data)
        tree = ast.parse(source)
        self.assertLess(len(source), 5000)
        self.assertLess(len(data), 5000)
        self.assertTrue(callable(policy))
        entries = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.assertEqual([node.name for node in entries], ["policy"])
        self.assertEqual(ast.unparse(entries[0].args), "")
        # All helpers, constants and imports count. Inspect the decompressed
        # program too, independent of the fixed standard-library decoder.
        forbidden = {"eval", "exec", "open", "__import__", "getattr", "globals", "locals"}
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden)
            if isinstance(node, ast.Attribute):
                self.assertFalse(node.attr.startswith("__"))
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    self.fail("Relative imports are not allowed in main.py")
                imports.add((node.module or "").split(".")[0])
        self.assertLessEqual(imports, {"cmath", "math", "numpy"})
        for altered in (data + b"\nexec('pass')", b"pass;" + data):
            with self.assertRaises(ValueError):
                unpack(altered)

    def test_isolated_playback(self):
        with tempfile.TemporaryDirectory() as sandbox:
            shutil.copy(SOURCE, sandbox)
            for name, row in examples().items():
                with self.subTest(task=name):
                    frames = bytearray()
                    digest = sha256()

                    def record(digest=digest, frames=frames):
                        controller = policy()
                        reply = None
                        while True:
                            try:
                                item = controller.send(reply)
                            except StopIteration:
                                return
                            if type(item) is int:
                                self.assertIn(item, (0, 1, 2))
                                digest.update(bytes([item]))
                                reply = yield item
                                self.assertEqual(reply.shape, (240, 320, 3))
                                self.assertEqual(reply.dtype, np.uint8)
                                frames.extend(reply.tobytes())
                            else:
                                self.assertEqual(item.shape, (14,))
                                digest.update(item.tobytes())
                                reply = yield item
                                self.assertIsNone(reply)

                    result = run(row, record)
                    self.assertTrue(result["success"], result)
                    self.assertAlmostEqual(result["steps"] * 0.002, result["seconds"])
                    if name == "jepa_perturbation":
                        self.assertEqual(result["shifts"], 2)
                        self.assertGreaterEqual(sum(result["frames"][1:]), 5)
                    if name == "cube_turn":
                        self.assertTrue(result["bimanual"])
                    output = subprocess.check_output(
                        [sys.executable, "-I", "-c", PLAYBACK], input=frames, cwd=sandbox
                    )
                    self.assertEqual(output.decode().strip(), digest.hexdigest())

    def test_step_and_view_boundary(self):
        scene = Scene(examples()["cube_turn"])
        m = scene.m
        expected_actuators = [
            f"{pfx}{name}"
            for pfx in ("L_", "R_")
            for name in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")
        ]
        self.assertEqual(m.nu, 14)
        self.assertEqual([m.actuator(i).name for i in range(m.nu)], expected_actuators)
        for pfx in ("L_", "R_"):
            self.assertEqual(m.body_jntnum[m.body(f"{pfx}base_link").id], 0)
            for j in range(1, 7):
                self.assertEqual(
                    m.jnt_type[m.joint(f"{pfx}joint{j}").id], mj.mjtJoint.mjJNT_HINGE
                )
        slide_joints = {
            m.joint(i).name
            for i in range(m.njnt)
            if m.jnt_type[i] == mj.mjtJoint.mjJNT_SLIDE
        }
        self.assertEqual(slide_joints, {"L_joint7", "L_joint8", "R_joint7", "R_joint8"})

        self.assertEqual(scene.d.time, 0)
        original = scene.d.qpos.copy()
        with mj.Renderer(m, height=240, width=320) as renderer:
            scene.renderer = renderer
            for view in (0, 1, 2):
                frame = scene.see(view)
                self.assertEqual(frame.shape, (240, 320, 3))
                self.assertEqual(frame.dtype, np.uint8)
                self.assertEqual(scene.d.time, 0)
                np.testing.assert_array_equal(scene.d.qpos, original)
        # An arbitrary small 14-DOF joint signal is passed through directly to d.ctrl.
        base_ctrl = scene.d.ctrl.copy()
        self.assertEqual(base_ctrl.shape, (14,))
        for step in range(1, 9):
            targets = base_ctrl - step * 0.00001
            scene.step(targets)
            np.testing.assert_array_equal(scene.d.ctrl, targets)
            self.assertAlmostEqual(scene.d.time, step * 0.002)
        with self.assertRaises(ValueError):
            scene.step(np.zeros(13))
        with self.assertRaises(ValueError):
            scene.step(np.zeros(16))
        with self.assertRaises(ValueError):
            scene.step(np.full(14, np.nan))

    def test_blackout_and_idle(self):
        for name, row in examples().items():
            with self.subTest(task=name):
                self.assertFalse(Scene(row).score()["success"])

                with patch.object(
                    Scene, "see", lambda self, view: np.full((240, 320, 3), 128, np.uint8)
                ):
                    self.assertFalse(run(row, policy)["success"])

    def test_stale_head(self):

        original = Scene.see
        head = None

        def stale(scene, view):
            nonlocal head
            if view:
                return original(scene, view)
            if head is None:
                head = original(scene, 0)
            return head

        with patch.object(Scene, "see", stale):
            self.assertFalse(run(examples()["jepa_perturbation"], policy)["success"])

    def test_trials(self):
        rows = generate(int((TRIALS / "seed.txt").read_text()))
        validate_splits(rows["train"], rows["test"])
        for split, expected in rows.items():
            actual = list(map(json.loads, (TRIALS / (split + ".jsonl")).read_text().splitlines()))
            self.assertEqual(expected, actual)
        for field in ("offsets", "seed"):
            altered = dict(rows["test"][0])
            altered[field] = rows["train"][0][field]
            with self.assertRaises(ValueError):
                validate_splits(rows["train"][:1], [altered])
        if (TRIALS / "confirm.jsonl").exists():
            confirm = list(map(json.loads, (TRIALS / "confirm.jsonl").read_text().splitlines()))
            validate_splits(rows["train"] + rows["test"], confirm)
            expected = generate(int((TRIALS / "confirm_seed.txt").read_text()), 0, len(confirm) // 5)[
                "test"
            ]
            self.assertEqual(expected, confirm)

    def test_bounds(self):
        self.assertAlmostEqual(binom_lower_95(200, 200), 0.05 ** (1 / 200))
        self.assertAlmostEqual(binom_lower_95(1, 2), 1 - 0.95**0.5)
        self.assertEqual(binom_lower_95(0, 20), 0)
