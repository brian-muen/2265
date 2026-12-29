"""Record the short video for posting: all five tasks, the first test trial of each.

Run from the project root. Pillow draws the text and is not installed otherwise:

    uv run --no-project --python .venv/bin/python --with pillow python -m benchmark.post post.mp4
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import scene
from .replay import ROOT, load_first_trials
from .rig import HAND_AWAY
from .studio import Studio

FPS, SPEED = 30, {"airpods_insertion": 2}  # Others play at 3x, or 1x while the hand is in.
W, H = 1440, 1080  # Plus a 480 px strip with the policy's three cameras.
FONT = "/System/Library/Fonts/SFNS.ttf"
ORDER = ("jepa_perturbation", "cube_turn", "marker_insertion", "airpods_insertion", "jepa")
DARK, LIGHT = (40, 44, 50), (255, 255, 255)


def text_layer(width, height, items, size, anchor, color, shadow=0):
    """Colour and opacity of (text, x, y) items, with an optional soft dark shadow."""
    font = ImageFont.truetype(FONT, size)
    font.set_variation_by_name("Semibold")

    def mask():
        image = Image.new("L", (width, height))
        draw = ImageDraw.Draw(image)
        for text, x, y in items:
            draw.text((x, y), text, font=font, anchor=anchor, fill=255)
        return image

    text = np.asarray(mask(), np.float32)[..., None] / 255
    blur = np.asarray(mask().filter(ImageFilter.GaussianBlur(size / 5)), np.float32)[..., None] / 255
    dark = np.minimum(1, shadow * blur)
    alpha = text + dark * (1 - text)
    return np.array(color, np.float32) * text / np.maximum(alpha, 1e-6), alpha


def blend(img, layer):
    rgb, alpha = layer
    return (img * (1 - alpha) + rgb * alpha).astype(np.uint8)


def record(out, split="test", run=None, tasks=ORDER):
    """`run(row, observer)` plays one trial and returns its score."""
    if run is None:
        from main import policy

        def run(row, observer):
            return scene.run(row, policy, observer)

    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W + 480}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow",
         "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE,
    )
    failed = []
    # The policy's cameras.
    names = [(n, 20, 360 * i + 342) for i, n in enumerate(("head", "left wrist", "right wrist"))]
    label = text_layer(480, H, names, 27, "ls", LIGHT, shadow=1.4)
    for task, _, row in load_first_trials(ROOT / "trials" / f"{split}.jsonl", list(tasks)):
        speed = SPEED.get(task, 3)
        # Playback speed, always on screen.
        speeds = {k: text_layer(W, H, [(f"{k}×", W - 36, 34)], 46, "ra", DARK) for k in {1, speed}}
        strip = np.full((H, 480, 3), (24, 27, 32), np.uint8)
        view, last, count, due = [], [None], [0], [0.0]

        def observer(m, d, view=view, last=last, count=count, strip=strip, speeds=speeds, speed=speed, due=due, task=task):
            if not view:
                view.append(Studio(task, m, W, H))
            if d.time >= due[0]:
                hand = m.nmocap and d.mocap_pos[0][2] > HAND_AWAY[2] / 2
                rate = 1 if hand else speed
                due[0] += rate / FPS
                count[0] += 1
                frame = np.hstack([blend(view[0].render(d), speeds[rate]), blend(strip, label)]).tobytes()
                last[0] = frame
                ffmpeg.stdin.write(frame)

        def on_frame(camera, frame, strip=strip):
            # The policy's latest image, enlarged without smoothing.
            big = np.asarray(Image.fromarray(frame).resize((480, 360), Image.NEAREST))
            strip[360 * camera : 360 * camera + 360] = big

        observer.on_frame = on_frame
        result = run(row, observer)
        print(task, "ok" if result["success"] else f"FAILED {result}", f"{count[0] / FPS:.1f}s", flush=True)
        failed += [task] * (not result["success"])
        ffmpeg.stdin.write(last[0] * (FPS // 2))
        view[0].close()
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError("ffmpeg failed")
    if failed:
        print("Failed trials are in the video:", ", ".join(failed))
    return not failed


if __name__ == "__main__":
    sys.exit(not record(sys.argv[1] if len(sys.argv) > 1 else "post.mp4"))
