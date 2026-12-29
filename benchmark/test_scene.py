"""Checks on the simulated props and the person's hand. No policy involved."""

import json
import unittest

import mujoco as mj
import numpy as np

from .replay import ROOT, TASKS
from .rig import HAND_AWAY, SLOT
from .scene import SEAT_Z, Scene, mate_side


def rows(task, count):
    with (ROOT / "trials" / "train.jsonl").open() as data:
        found = (r for r in map(json.loads, data) if r["task"] == task)
        return [next(found) for _ in range(count)]


def idle(scene, steps):
    control = scene.d.ctrl.copy()
    for _ in range(steps):
        scene.step(control)


class SceneTest(unittest.TestCase):
    def test_props_rest_where_they_start(self):
        for task, _ in TASKS:
            for row in rows(task, 5):
                scene = Scene(row)
                before = {n: scene.d.body(n).xpos.copy() for n in scene.poses}
                idle(scene, 1500)
                with self.subTest(task=task, seed=row["seed"]):
                    for n, p in before.items():
                        self.assertLess(np.linalg.norm(scene.d.body(n).xpos - p), 0.002, n)
                    self.assertFalse(scene.d.warning.number.any())
                    self.assertFalse(scene.score()["success"])

    def test_both_slots_are_used_and_hold_an_earbud(self):
        sample = rows("airpods_insertion", 40)
        self.assertEqual({mate_side(r) for r in sample}, {-1, 1})
        row = sample[0]
        scene = Scene(row)
        # Put the loose earbud in the free slot and shut the lid by hand.
        d, side = scene.d, -mate_side(row)
        mate, bud = d.body("mate"), scene.m.body("bud")
        shift = d.body("case").xmat.reshape(3, 3) @ np.array([2 * side * SLOT, 0, 0])
        joint = d.joint(int(bud.jntadr[0]))
        joint.qpos[:3], joint.qpos[3:] = mate.xpos + shift, mate.xquat
        d.joint("lid").qpos[0] = 0
        idle(scene, 1000)
        scene.lift["bud"] = 100
        self.assertTrue(scene.score()["success"], scene.score())
        self.assertAlmostEqual(d.body("bud").xpos[2], SEAT_Z, delta=0.0005)
        # Losing the earbud that was already there must fail the trial.
        d.joint(int(scene.m.body("mate").jntadr[0])).qpos[:3] = [0, 0.2, 0.007]
        idle(scene, 500)
        self.assertFalse(scene.score()["success"])

    def test_hand_moves_only_its_block(self):
        for row in rows("jepa_perturbation", 5):
            scene = Scene(row)
            name = row["perturbation"]["block"]
            target = complex(0, -10)
            before = {n: scene.d.body(n).xpos.copy() for n in "JEPA"}
            scene.carry = dict(name=name, to=target, yaw=0.3, start=scene.steps, grab=None)
            scene.displaced = 2
            largest = 0.0
            for _ in range(1500):
                last = scene.d.body(name).xpos.copy()
                scene.step(scene.d.ctrl.copy())
                largest = max(largest, np.linalg.norm(scene.d.body(name).xpos - last))
            with self.subTest(seed=row["seed"]):
                self.assertLess(largest, 0.003)  # No teleporting: under 1.5 m/s.
                self.assertIsNone(scene.carry)
                np.testing.assert_allclose(scene.d.mocap_pos[0], HAND_AWAY)
                self.assertLess(abs(scene.pose(name)[0] - target), 1.5)
                for n in set("JEPA") - {name}:
                    self.assertLess(np.linalg.norm(scene.d.body(n).xpos - before[n]), 0.002)

    def test_hand_is_visible_to_the_policy_camera(self):
        row = rows("jepa_perturbation", 1)[0]
        scene = Scene(row)
        away = scene.see(0).astype(int)
        scene.d.mocap_pos[0] = scene.d.body(row["perturbation"]["block"]).xpos
        mj.mj_forward(scene.m, scene.d)
        self.assertGreater((abs(scene.see(0).astype(int) - away).max(2) > 60).sum(), 400)


if __name__ == "__main__":
    unittest.main()
