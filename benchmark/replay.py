"""Render a silent multi-task MP4 replay using real MuJoCo state from scene.run."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np

import main as policy_mod

from . import scene as scene_mod
from .studio import Studio

ROOT = Path(__file__).resolve().parent

TASKS = (
    ("jepa", "JEPA - SPELL LETTERS"),
    ("cube_turn", "CUBE TURN - 90 DEG FACE TWIST"),
    ("marker_insertion", "MARKER INSERTION - CUP PLACEMENT"),
    ("airpods_insertion", "EARBUD INSERTION & LID"),
    ("jepa_perturbation", "JEPA - TWO DISPLACEMENTS"),
)

# Compact 5x7 uppercase/digit bitmap font (each int packs 7 rows of 5 bits, MSB top-left).
_FONT = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "-": (0, 0, 0, 14, 0, 0, 0),
    "/": (1, 2, 2, 4, 8, 8, 16),
    "&": (12, 18, 20, 8, 21, 18, 13),
    ".": (0, 0, 0, 0, 0, 12, 12),
    ":": (0, 12, 12, 0, 12, 12, 0),
    "(": (2, 4, 8, 8, 8, 4, 2),
    ")": (8, 4, 2, 2, 2, 4, 8),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 6, 8, 16, 31),
    "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (14, 16, 30, 17, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (28, 18, 17, 17, 17, 18, 28),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 14),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "J": (7, 2, 2, 2, 18, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 27, 17),
    "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "Z": (31, 1, 2, 4, 8, 16, 31),
}


def make_label_overlay(
    text: str, width: int, height: int
) -> tuple[slice, slice, np.ndarray, np.ndarray]:
    """Precompute a crisp static top-left HUD banner (no external font deps)."""
    scale = 2 if width >= 800 else 1
    pad_x, pad_y = 14 * scale // 2, 9 * scale // 2
    char_w, char_h = 6 * scale, 7 * scale
    s = text.upper()
    bw = min(width - 32, len(s) * char_w - scale + 2 * pad_x + 4)
    bh = char_h + 2 * pad_y
    rgb = np.full((bh, bw, 3), (18, 22, 29), dtype=np.float32)
    alpha = np.full((bh, bw, 1), 0.78, dtype=np.float32)
    # Left accent bar
    rgb[:, : max(3, 2 * scale)] = (72, 162, 240)
    alpha[:, : max(3, 2 * scale)] = 0.96
    # Glyph pixels
    x0 = pad_x + max(3, 2 * scale)
    for ch in s:
        bits = _FONT.get(ch, _FONT[" "])
        if x0 + 5 * scale > bw - pad_x:
            break
        for r, row_bits in enumerate(bits):
            for c in range(5):
                if row_bits & (1 << (4 - c)):
                    y = pad_y + r * scale
                    x = x0 + c * scale
                    rgb[y : y + scale, x : x + scale] = (242, 245, 250)
                    alpha[y : y + scale, x : x + scale] = 1.0
        x0 += char_w
    ox, oy = 18, 16
    return slice(oy, oy + bh), slice(ox, ox + bw), rgb, alpha


def apply_overlay(img: np.ndarray, overlay) -> np.ndarray:
    ys, xs, rgb, alpha = overlay
    out = img.copy()
    patch = out[ys, xs].astype(np.float32)
    out[ys, xs] = (patch * (1.0 - alpha) + rgb * alpha).astype(np.uint8)
    return out


def _add_geom(scn, gtype, size, pos, mat, rgba, castshadow: int = 1, emission: float = 0.0) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mj.mjv_initGeom(
        g,
        int(gtype),
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(mat, dtype=np.float64).reshape(9),
        np.asarray(rgba, dtype=np.float32),
    )
    g.castshadow = castshadow
    g.emission = emission
    scn.ngeom += 1


def configure_lighting(scn) -> None:
    """Balanced studio lighting for dark PiPER meshes and bright/dark props."""
    scn.lights[0].ambient[:] = 0.30
    scn.lights[0].diffuse[:] = 0.42
    scn.lights[0].specular[:] = 0.18
    if scn.nlight > 1:
        key = scn.lights[1]
        key.pos[:] = (0.16, -0.08, 1.85)
        key.cutoff = 75.0
        key.exponent = 1.5
        key.diffuse[:] = 0.36
        key.specular[:] = 0.14


def add_backdrop(scn) -> None:
    """Visual-only seamless slate studio surround so dark arms/props read clearly."""
    eye = np.eye(3)
    col = (0.15, 0.18, 0.23, 1.0)
    for pos, size in (
        ([0.0, 2.6, 1.0], [4.8, 0.02, 2.4]),
        ([0.0, -2.6, 1.0], [4.8, 0.02, 2.4]),
        ([3.2, 0.0, 1.0], [0.02, 4.8, 2.4]),
        ([-3.2, 0.0, 1.0], [0.02, 4.8, 2.4]),
        ([0.0, 0.0, -0.015], [4.8, 4.8, 0.01]),
    ):
        _add_geom(scn, mj.mjtGeom.mjGEOM_BOX, size, pos, eye, col, castshadow=0, emission=0.72)


def _has_body(m, name: str) -> bool:
    return mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, name) >= 0


def setup_camera(task: str, m, d) -> mj.MjvCamera:
    """Compute a steady front-oblique 3rd-person camera framing both PiPER arms and props."""
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    if task == "cube_turn" and _has_body(m, "cube"):
        cp = d.body("cube").xpos
        # Front-oblique angle opposite the cube's X offset so neither arm blocks the cube.
        side = 1.0 if cp[0] <= 0.0 else -1.0
        cam.lookat[:] = [float(np.clip(cp[0] * 0.25, -0.03, 0.03)), -0.02, 0.125]
        cam.distance = 1.06
        cam.azimuth = 90.0 + side * 16.0
        cam.elevation = -32.0
    elif task == "airpods_insertion" and _has_body(m, "bud") and _has_body(m, "case"):
        bp = d.body("bud").xpos
        kp = d.body("case").xpos
        mid_x = 0.5 * (bp[0] + kp[0])
        cam.lookat[:] = [float(np.clip(mid_x * 0.25, -0.03, 0.03)), -0.02, 0.12]
        cam.distance = 1.06
        cam.azimuth = 90.0
        cam.elevation = -35.5
    elif task == "marker_insertion" and all(_has_body(m, n) for n in ("black", "red", "cup")):
        cam.lookat[:] = [0.0, 0.02, 0.135]
        cam.distance = 1.14
        cam.azimuth = 90.0
        cam.elevation = -37.5
    else:
        # JEPA / JEPA perturbation: view from -Y toward +Y so J-E-P-A reads left-to-right.
        cam.lookat[:] = [0.0, -0.01, 0.125]
        cam.distance = 1.12
        cam.azimuth = 90.0
        cam.elevation = -37.5
    return cam


def detail_camera(cam, d, task: str) -> str:
    """Track the manipulated object for the viewer. Never used by the policy."""
    cube = task == "cube_turn"
    cam.lookat[:] = d.body("cube" if cube else "bud").xpos
    cam.lookat[2] += 0.01 if cube else 0.003
    cam.distance = 0.28 if cube else 0.16
    cam.azimuth = 246 if cube else 274
    cam.elevation = -18
    if not cube and cam.lookat[0] > 0.045:
        # Cut to the front of the dock so its lid cannot hide the insertion.
        dock = d.body("case")
        cam.azimuth = 60 + np.degrees(np.arctan2(dock.xmat[3], dock.xmat[0]))
        cam.elevation = -22
        cam.lookat[2] -= 0.017
    joint = "turn" if cube else "lid"
    angle = int(round(np.degrees(d.joint(joint).qpos[0])))
    return f"VIEWER  /  {joint.upper()}  {angle} DEG"


def load_first_trials(path: Path, task_names: list[str]) -> list[tuple[str, str, dict]]:
    labels = dict(TASKS)
    found: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            t = row["task"]
            if t in task_names and t not in found:
                found[t] = row
                if len(found) == len(task_names):
                    break
    missing = [t for t in task_names if t not in found]
    if missing:
        raise ValueError(f"Task(s) not found in {path}: {', '.join(missing)}")
    return [(t, labels.get(t, t.upper().replace("_", " ")), found[t]) for t in task_names]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record a silent multi-task MP4 replay via scene.run.")
    p.add_argument("--split", choices=("train", "test", "confirm"), default="train")
    p.add_argument("--out", type=Path, default=Path("replay.mp4"))
    p.add_argument("--trials", type=Path, default=ROOT / "trials")
    p.add_argument(
        "--task", type=str, default=None, help="Comma-separated subset of tasks (default: all 5)"
    )
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument(
        "--speed", type=float, default=1.0, help="Sim seconds per video second (default: 1.0)"
    )
    p.add_argument("--hold", type=float, default=0.6, help="Seconds to hold final real frame per task")
    p.add_argument(
        "--inputs",
        action="store_true",
        help="Show last policy RGB frames at native size, requires height 720",
    )
    p.add_argument("--no-label", action="store_true", help="Disable static task title overlay")
    p.add_argument(
        "--detail", action="store_true",
        help="Viewer-only tracking shot and hinge angle for the cube or earbud",
    )
    p.add_argument(
        "--studio", action="store_true",
        help="Draw the same motion with a nicer viewer-only model, see studio.py",
    )
    args = p.parse_args(argv)
    if args.fps < 1 or args.width < 64 or args.height < 64 or args.speed <= 0 or args.hold < 0:
        p.error("Invalid numeric option")
    if args.inputs and args.height != 720:
        p.error("--inputs requires --height 720")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    all_names = ["cube_turn", "airpods_insertion"] if args.detail else [t for t, _ in TASKS]
    if args.task:
        selected_names = [t.strip() for t in args.task.split(",") if t.strip()]
    else:
        selected_names = all_names
    if args.detail and set(selected_names) - set(all_names):
        raise ValueError("--detail only supports cube_turn and airpods_insertion")
    trials = load_first_trials(args.trials / f"{args.split}.jsonl", selected_names)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{args.width + 320 * args.inputs}x{args.height}",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "19",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(args.out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    total_frames = 0
    dt_sim = args.speed / args.fps
    start_hold = round(0.35 * args.fps)
    end_hold = round(args.hold * args.fps)

    try:
        for idx, (task, title, row) in enumerate(trials, 1):
            label = f"{idx}/{len(trials)}   {title}  /  {args.split.upper()}  /  {args.speed:g}X"
            if args.studio:
                label += "  /  DISPLAY RENDER"
            feeds = np.full((720, 320, 3), (26, 32, 40), dtype=np.uint8)

            def on_frame(camera, frame, feeds=feeds):
                name = ("HEAD", "LEFT WRIST", "RIGHT WRIST")[camera]
                caption = f"{name} - LAST INPUT" if frame is not None else f"{name} - UNUSED"
                zone = feeds[camera * 240 : camera * 240 + 240]
                zone[:] = apply_overlay(
                    frame if frame is not None else zone, make_label_overlay(caption, 320, 240)
                )
                zone[0] = [28, 33, 41]

            for channel in range(3):
                on_frame(channel, None)
            overlay = None if args.no_label else make_label_overlay(label, args.width, args.height)
            state = {"ren": None, "cam": None, "next_t": None, "last_bytes": None, "frames": 0}

            def emit(frame_bytes: bytes, repeat: int = 1, state=state) -> None:
                nonlocal total_frames
                for _ in range(repeat):
                    proc.stdin.write(frame_bytes)
                state["frames"] += repeat
                total_frames += repeat

            def observer(m, d, state=state, task=task, overlay=overlay, feeds=feeds, emit=emit) -> None:
                if state["ren"] is None:
                    if args.studio:
                        state["ren"] = Studio(task, m, args.width, args.height)
                        state["cam"] = state["ren"].cam
                    else:
                        # Visual-only settings; never alter physics parameters or state.
                        m.vis.global_.offwidth = max(m.vis.global_.offwidth, args.width)
                        m.vis.global_.offheight = max(m.vis.global_.offheight, args.height)
                        state["ren"] = mj.Renderer(m, height=args.height, width=args.width)
                        state["cam"] = setup_camera(task, m, d)

                t = float(d.time)
                first = state["next_t"] is None
                if not first and t < state["next_t"] - 1e-9:
                    return
                if first:
                    state["next_t"] = t + dt_sim
                else:
                    while state["next_t"] <= t + 1e-9:
                        state["next_t"] += dt_sim

                ren = state["ren"]
                if args.detail:
                    readout = detail_camera(state["cam"], d, task)
                if args.studio:
                    img = ren.render(d, state["cam"] if args.detail else None)
                else:
                    ren.update_scene(d, camera=state["cam"])
                    configure_lighting(ren.scene)
                    add_backdrop(ren.scene)
                    img = ren.render()
                if overlay is not None:
                    img = apply_overlay(img, overlay)
                    if args.detail:
                        img[-64:] = apply_overlay(img[-64:], make_label_overlay(readout, args.width, 64))
                fb = (np.hstack((img, feeds)) if args.inputs else img).tobytes()
                state["last_bytes"] = fb
                emit(fb, repeat=(1 + start_hold) if first else 1)

            if args.inputs:
                observer.on_frame = on_frame
            try:
                res = scene_mod.run(row, policy_mod.policy, observer=observer)
            finally:
                if state["ren"] is not None:
                    state["ren"].close()

            if state["last_bytes"] is not None and end_hold > 0:
                emit(state["last_bytes"], repeat=end_hold)

            saved = ROOT / "results" / f"{args.split}.json"
            if saved.exists() and args.trials.resolve() == (ROOT / "trials").resolve():
                report = json.loads(saved.read_text())
                episode = next((e for e in report["episodes"] if e["seed"] == row["seed"]), None)
                digest = hashlib.sha256(Path(policy_mod.__file__).read_bytes()).hexdigest()
                recorded = report["sha256"]["code"].get("main.py") or report["sha256"]["code"].get(
                    "policy.py"
                )
                if episode and recorded == digest:
                    if any(res[k] != episode[k] for k in res):
                        raise RuntimeError(f"Replay diverges from the recorded run for {task}")
            status = "ok" if res.get("success") else "fail"
            print(
                f"[{idx}/{len(trials)}] {task:<18s} {status:<4s} "
                f"sim={res.get('seconds', 0):.2f}s  frames={state['frames']}"
            )
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")
    print(f"wrote {args.out} ({total_frames} frames, {total_frames / args.fps:.2f}s @ {args.fps} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
