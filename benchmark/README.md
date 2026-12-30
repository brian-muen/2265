# A small RGB controller for five manipulation tasks

The complete controller is [main.py](../main.py). Its entire UTF-8 file is **2,265 bytes** (packed with a fixed standard-library `zlib` mixed-radix decoder around **4,050 bytes** of Python source, inspectable without importing or executing via `python -m benchmark.unpack`). Everything—imports (`numpy` only inside the unpacked program), analytical 6-DOF AgileX PiPER IK, sensing, state, timing, cubic trajectory generation and holds—counts inside those bytes. Python, NumPy, the MuJoCo plant, cameras, scoring and display are dependencies or benchmark infrastructure. No training examples, trajectories, weights or other project files are loaded by the function.

This is an independent simulation inspired by [Jiayi Weng’s challenge](https://x.com/Trinkle23897/status/2137792253796175998) and the [INTACT-Zero demonstrations](https://roboparty.github.io/INTACT-Zero/). The [published repository at d592ca1](https://github.com/Roboparty/INTACT-Zero/tree/d592ca1ab01f3c72c85cf135fb546392b3636644) contains presentation materials. I found no official environment, checkpoint, scoring code, camera calibration or action specification there. The [letter simulation video](https://roboparty.github.io/INTACT-Zero/media/sim/jepa_sim.mp4) labels head and wrist views at 320 × 240. Matching that pixel budget does not establish equivalent observation or control difficulty.

## What the scenes model

Checked against INTACT-Zero's published real and simulated footage. Nothing official specifies dimensions,
so sizes are estimates.

| Scene | Modelled |
| --- | --- |
| All | Two PiPER arms in the demonstration's black, grey booth walls, 320 × 240 cameras. The head camera looks 45° down from behind the arms, with its pose estimated from their head view. |
| Letters | Round J hook and P bowl, red P. |
| Cube | 57 mm six-colour cube. Colours do not reveal which layer turns. |
| Markers | Round 16 mm markers that can roll, white barrels with a coloured cap, and a free-standing round cup that can be knocked over. |
| Earbud | Round-headed earbud on a blue cloth. The case has two slots, 30 mm apart, and one already holds an identical earbud on a random side. That earbud must still be seated at the end. |
| Disturbed letters | A visible hand reaches in, carries the letter and leaves, twice. It can block the cameras. |

Known simplifications:

- Only one layer of the cube turns, and it is always the same one.
- The hand follows a prescribed path and cannot collide with anything. The letter it holds does collide.
- The earbud case is fixed to its dock, has no magnets, and its lid is a flat plate with a short front lip.
- Earbuds run on PiPER arms. The demonstration used a different robot, Gento Luna V3.
- Servo gains are 5–45 times the stock model's (fingers are the 45) and have not been checked on hardware.
- Contacts are rigid. Rubber fingertips are approximated by extra friction against twisting and rocking.
- The marker task has two markers, one per arm. Materials are plain colours without texture, glare or wear.
- Camera calibration is known to within 0.25 mm, with ±1 level of pixel noise and random exposure and tint.
- Start positions and angles vary over limited ranges (yaw ±0.65 rad), with no clutter or other objects.

## Results

The frozen 2,265-byte controller passed **999/1,000 (99.90%)** on the held-out original test split ([test.json](results/test.json)) and **3,498/3,500 (99.94%)** on a fresh post-freeze confirmation split ([confirm.json](results/confirm.json), seed `6401326131873126650`, 700 episodes per task). For the specified randomization distribution, the simultaneous one-sided 95% Bonferroni lower bound across all five tasks is **99.06%–99.34%** per task (every task strictly exceeds 99% simultaneously). That interval addresses sampling error only; it cannot account for changing the simulator, policy interface or robot.

| Task | Test (200/task) | Fresh confirm (700/task) | Simultaneous 95% LB | Median sim seconds (confirm) | RGB frames med / max (confirm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Letter arrangement (`jepa`) | 200/200 (100.0%) | 700/700 (100.0%) | 99.34% | 25.8 | 15 / 19 |
| Cube face turn (`cube_turn`) | 200/200 (100.0%) | 700/700 (100.0%) | 99.34% | 14.6 | 2 / 2 |
| Marker insertion (`marker_insertion`) | 200/200 (100.0%) | 700/700 (100.0%) | 99.34% | 12.8 | 3 / 3 |
| Earbud insertion and lid (`airpods_insertion`) | 200/200 (100.0%) | 699/700 (99.86%) | 99.06% | 13.9 | 3 / 3 |
| Recovery after two hand carries (`jepa_perturbation`) | 199/200 (99.5%) | 699/700 (99.86%) | 99.06% | 34.3 | 25 / 35 |
| **Overall** | **999/1,000 (99.90%)** | **3,498/3,500 (99.94%)** | **99.82%** (overall 95% LB) | — | — |

A studio replay of the first test episode of all five tasks (`jepa_perturbation`, `cube_turn`, `marker_insertion`, `airpods_insertion`, `jepa` — all 5/5 passed, with the policy's three camera inputs alongside) can be generated locally via `benchmark.post` (see below).

## What crosses the boundary

A new zero-argument generator `policy()` starts each episode. Its only replies are images and `None`.

- An integer request of `0`, `1` or `2` returns a `240 × 320 × 3` uint8 RGB array from the head, left wrist or right wrist camera. A read does not advance the clock or modify simulator state. There is no depth, segmentation buffer, pose, joint proprioception, task identifier, reward, actuator feedback, seed or simulator handle.
- A 14-element finite float vector goes directly into MuJoCo's `d.ctrl` array (`L_joint1..6`, `L_gripper`, `R_joint1..6`, `R_gripper`). The benchmark takes exactly one 2 ms physics step and returns `None`. Both AgileX PiPER bases are fixed rigidly to the table at `(±0.22, -0.26, 0)` facing `+Y`, with six revolute arm hinges and two mirrored finger slides per arm (zero floating Cartesian joints).
- The function emits both arms' joint targets at 500 Hz. It maintains its own joint-target state, runs analytical 6-DOF inverse kinematics inside `main.py`, sets travel duration from joint and gripper deltas, applies cubic interpolation, and emits every hold (60 initial ticks, 55 after each waypoint, 100-tick frame-diff waits when observing disturbances, and 900 final settle ticks). Ending the generator scores the current state without further stepping.

Inside `main.py`, each frame is normalized by its channel-wise median and back-projected onto nominal object planes using the known head (45° downward, wall rows `< 60` masked) and nearly-vertical wrist camera geometry:

- **Letters (`jepa` / `jepa_perturbation`)**: Color-invariant chroma segmentation (`ptp > 0.35`) and 4-connected flood-fill isolate each letter without a per-letter RGB lookup table. Principal-axis alignment plus a 3-probe geometric occupancy test classifies `J`, `E`, `P`, `A`. The idea of telling letters apart by shape with three probes comes from [Yipeng Gao's code-solve-jepa](https://github.com/gaoypeng/gaoypeng.github.io/tree/main/code-solve-jepa). Color-agnostic frame-to-frame difference waits pause until the moving human hand finishes carrying and leaves the view.
- **Cube (`cube_turn`)**: Yellow top-face stickers locate the 57 mm cube and the 4th complex moment recovers its yaw modulo 90° (`|yaw| ≤ 0.65 < π/4`), guiding a bimanual midair 90° face twist.
- **Markers (`marker_insertion`)**: Colored ink caps/bands localize each round marker and its cap end along the principal axis before dropping both vertically into the free-standing round cup.
- **Earbud (`airpods_insertion`)**: Blue-table detection selects the task; the right wrist camera segments the case/dock and compares the relative brightness of the two `±15 mm` slot patches directly (darker = empty slot, invariant to exposure/tint) so the loose earbud is handed off and inserted into the empty well without disturbing the seated twin, followed by closing the physical lid.

## Assumptions and scoring

Two MuJoCo Menagerie AgileX PiPER 6-DOF arms have full link and fingertip collisions, Menagerie joint ranges and actuator force limits, gravity compensation, and simulation-tuned position servo gains. Grasped parts are free bodies held by friction with no scripted attachments. The benchmark requires both arm tips raised above `120 mm`, zero robot–prop contacts, low residual prop velocities (`max |qvel[16:]| < 0.05`), finite positions and zero MuJoCo warnings. The limits are 60 simulated seconds (30,000 steps) and 100 image requests.

| Scene | Required outcome |
| --- | --- |
| Letters | All four shaped pieces (with rounded J hook and red rounded P bowl) lifted above 50 mm and placed face-up in the `J E P A` row. Worst center error `< 5 mm`, worst yaw error `< 5°`. |
| Cube | One working hinged face on a six-color 57 mm cube (no color cue identifies the turning layer). Both hands must simultaneously contact their respective layers with both finger pads while raised `> 70 mm` and near 90°. Must finish upright on the table within 10 mm of start and within 5° of 90°. |
| Markers | Two round rolling markers (white barrels with colored caps) lifted `> 155 mm`, rotated upright (`xmat[7] > 0.96`), and seated inside a free-standing round cup (`r < 26 mm`, `64 < z < 74 mm`) without knocking the cup over (`up > 0.99`). |
| Earbud | Round-headed earbud lifted `> 60 mm`, inserted into the empty slot of a fixed two-slot dock (`|x|, |y| < 2.5 mm`, `|z - SEAT_Z| < 1 mm`, upright `> 0.99`), while the identical pre-seated twin earbud stays seated within the same tolerances and the physical lid closes within `5°`. |
| Disturbed letters | Same final `J E P A` geometry after two mandatory interventions where a visible human hand smoothly reaches in, carries a letter to a new pose (during approach and again after placement, avoiding overlap with other letters), and leaves. |

The input manifests store normalized random offsets. The benchmark permutes letter slots, varies initial XY and yaw (`±0.65 rad`), chooses the occupied earbud slot from the episode seed, and randomizes prop mass/inertia (`±10%`), surface friction (`±10%`), light intensity and color cast, camera XY (`±0.25 mm`) and pixel noise (`±1` level). This experiment assumes a clean tabletop, known nominal geometry/calibration, and simulation servo gains. Arbitrary orientations, clutter, occlusion beyond the scripted hand, changed materials, real arm dynamics and physical transfer remain untested.

## Reproduce from the project root

Use Python 3.12 with an OpenGL context for MuJoCo. The recorded runs used the standard CPU physics engine on macOS. Only video export needs FFmpeg (and Pillow for `benchmark.post`).

```sh
uv venv --python 3.12
uv pip install -r benchmark/requirements.txt
wc -c main.py
.venv/bin/python -m benchmark.unpack | wc -c
.venv/bin/python -m unittest -v benchmark.test_policy benchmark.test_scene benchmark.test_studio
.venv/bin/python -m benchmark.evaluate --split test --jobs 6 --out /tmp/test.json
.venv/bin/python -m benchmark.evaluate --split confirm --jobs 6 --out /tmp/confirm.json
uv run --no-project --python .venv/bin/python --with pillow python -m benchmark.post /tmp/post.mp4
```

(`uv sync --python 3.12` also installs the pinned `pyproject.toml` dependencies `mujoco==4.2.0` and `numpy==2.6.0`.)

For a quick check add `--limit 2` to the evaluator. The generator accepts `--seed` and `--out` for a new 80/20 dataset. To add a fresh confirmation sample to that directory run the generator again with the same output path, a different seed and `--confirm 700`. The tests regenerate the stored manifests and check that the splits share neither seeds nor initial layouts.

## Evidence

- [Size comparison](results/size_comparison.json) records the exact UTF-8 byte counts and SHA-256 digests of the unpacked Python source (`4,050 B`, `6c548a9d...`) and packed `main.py` (`2,265 B`, `1b7a4cec...`), verifying bit-for-bit identical camera-request and 14-DOF actuator traces across the first four training episodes of all five tasks (20/20 episodes).
- [Original test](results/test.json) records the frozen 2,265-byte controller on all 200 original test episodes per task (**999/1,000 = 99.90%**; single miss: `jepa_perturbation` seed `6116906507348983964`).
- [Fresh confirmation](results/confirm.json) records the primary independent evaluation on 700 brand-new episodes per task (seed `6401326131873126650`, generated after freezing the 2,265-byte controller `1b7a4cec...`): **3,498/3,500 = 99.94%** (two misses: `airpods_insertion` seed `507176184085083219` and `jepa_perturbation` seed `1058716471652106068`). All episodes count; every SHA-256 hash of code, `piper.xml`, assets, controller and manifests is recorded in the JSON report. Per-task simultaneous lower bounds use one-sided Clopper–Pearson intervals with a Bonferroni correction across five tasks (`α = 0.05 / 5`). Note: `test.json` and `confirm.json` were recorded on the exact same controller bytes (`1b7a4cec...`) and exact same `scene.py`, `rig.py`, `glyphs.py`, `generate.py`, `assets/`, and `trials/` before the controller file was renamed from `policy.py` to `main.py`, so those archived reports list the filename key `"policy.py"` and the pre-rename `evaluate.py` hash.
- [First test (historical)](results/first_test.json) is retained from an earlier 2,493-byte controller and scene revision and has a different policy and scene hash.
- The isolation test (`benchmark.test_policy`) statically decodes `main.py` via [unpack.py](unpack.py) without executing it to verify AST, imports (`numpy` only), absence of forbidden builtins/dunders, and tamper rejection; copies only `main.py` into a temporary directory under `python -I` and verifies the exact SHA-256 digest of every requested camera and emitted 14-DOF target from recorded RGB bytes alone; and verifies that idle, camera blackout, and stale head frames fail.

## Studio replays

`python -m benchmark.replay --split test --studio --inputs` records runs with studio lighting, a
gridded table and closer cameras. [studio.py](studio.py) copies the simulation's state into a separate model
used only for drawing, with the same props. The policy still receives the plain camera images shown beside
the video. `python -m benchmark.test_studio` checks that camera frames, commands and physics states are
identical with and without it, and `python -m benchmark.test_scene` checks the props and the hand.

[post.py](post.py) records the short video for posting: the first test trial of each task, whether it passes
or fails, with the policy's three camera images alongside and 1× slow-motion while the hand is in view. It needs Pillow; see the command above.
