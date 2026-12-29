"""The viewer-only studio renderer must not change anything the policy sees or does."""

import hashlib
import unittest

import main as policy

from . import replay, scene
from .studio import Studio


def fingerprint(row, task, studio):
    digest, view = hashlib.sha256(), []

    def observer(m, d):
        digest.update(d.ctrl.tobytes() + d.qpos.tobytes() + d.qvel.tobytes())
        if studio and round(d.time / 0.002) % 100 == 0:
            if not view:
                view.append(Studio(task, m, 320, 180))
            view[0].render(d)

    observer.on_frame = lambda camera, frame: digest.update(bytes([camera]) + frame.tobytes())
    result = scene.run(row, policy.policy, observer)
    for v in view:
        v.close()
    return digest.hexdigest(), result


class StudioTest(unittest.TestCase):
    def test_policy_run_is_identical(self):
        names = [t for t, _ in replay.TASKS]
        for task, _, row in replay.load_first_trials(replay.ROOT / "trials" / "train.jsonl", names):
            with self.subTest(task=task):
                self.assertEqual(fingerprint(row, task, False), fingerprint(row, task, True))


if __name__ == "__main__":
    unittest.main()
