"""Viewer-only lighting, table and cameras for replays.

The simulated model is never edited. Each frame, Studio copies joint positions
and fixture poses out of it into a separate model that exists only to be drawn.
Props and arms are the ones the policy's cameras see, defined in rig.py.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from math import cos, pi, sin

import mujoco as mj
import numpy as np

from .rig import ARM_COLORS, xml

def studio_xml(task, poses, width, height):
    root = ET.fromstring(xml(task, poses))
    assets, world, visual = root.find("asset"), root.find("worldbody"), root.find("visual")
    for mat in assets.findall("material"):
        if mat.get("name") in ARM_COLORS:
            mat.attrib.update(specular=".45", shininess=".45")
    blue = task == "airpods_insertion"
    top, line = (".21 .40 .68", ".42 .59 .82") if blue else (".93 .945 .955", ".79 .83 .86")
    for tag, attrs in (
        ("texture", dict(name="sky", type="skybox", builtin="gradient", rgb1=".93 .95 .98", rgb2=".70 .76 .84",
                         width="512", height="3072")),
        ("texture", dict(name="grid", type="2d", builtin="flat", mark="edge", rgb1=top, rgb2=top, markrgb=line,
                         width="160", height="160")),
        ("material", dict(name="grid", texture="grid", texuniform="true", texrepeat="20 20", specular=".08",
                          shininess=".2", reflectance="0")),
    ):
        ET.SubElement(assets, tag, attrs)

    visual.clear()
    ET.SubElement(visual, "global", {"offwidth": str(width), "offheight": str(height)})
    ET.SubElement(visual, "quality", {"offsamples": "8", "shadowsize": "4096"})
    ET.SubElement(visual, "headlight", {"ambient": ".53 .53 .54", "diffuse": ".18 .18 .18", "specular": ".05 .05 .05"})
    ET.SubElement(visual, "map", {"znear": "0.02", "shadowclip": "0.9"})

    for light in world.findall("light"):
        world.remove(light)
    # Several slightly offset copies of one light blur its shadow edges.
    count = 16  # More would each be dim enough to lose brightness to 8-bit rounding.
    for k in range(count):
        a = 2.4 * k  # Golden-angle spiral, an even disc of lights.
        r = 0.045 * ((k + 0.5) / count) ** 0.5
        x, y = -0.55 + r * cos(a), 0.50 + r * sin(a)
        ET.SubElement(world, "light", {
            "directional": "true", "pos": f"{x} {y} 1.7", "dir": f"{-x} {-y} -1.7",
            "diffuse": " ".join([f"{0.72 / count}"] * 3), "specular": " ".join([f"{0.30 / count}"] * 3),
            "ambient": "0 0 0", "castshadow": "true",
        })
    for wall in [g for g in world.findall("geom") if g.get("name", "").startswith("wall")]:
        world.remove(wall)  # Some viewer cameras look in from behind them.
    table = next(g for g in world.findall("geom") if g.get("name") == "table")
    table.attrib.update(type="box", size=".75 .55 .02", pos="0 0 -.02", material="grid")
    # Brackets from the wrist to each camera housing. Only viewers see these.
    for body in world.iter("body"):
        if body.get("name") in ("L_link6", "R_link6"):
            for size, pos in (("0.0025 0.017 0.013", "-0.0455 0 0.020"), ("0.012 0.013 0.0025", "-0.034 0 0.0095")):
                ET.SubElement(body, "geom", {
                    "type": "box", "size": size, "pos": pos, "rgba": "0.90 0.91 0.93 1", "mass": "0",
                    "contype": "0", "conaffinity": "0", "group": "2",
                })
    return ET.tostring(root, encoding="unicode")


# Look-at point or followed body, distance, azimuth, elevation.
LETTERS = ((0, 0.02, 0), 0.84, 90, -68)
SHOTS = {
    "jepa": LETTERS,
    "jepa_perturbation": LETTERS,
    "cube_turn": ("cube", 0.46, 235, -20),
    "marker_insertion": ((0, 0.10, 0.07), 0.60, 250, -30),
    "airpods_insertion": ("bud", 0.36, 200, -22),
}


class Studio:
    def __init__(self, task, m, width, height, supersample=2):
        poses = {n: (0j, 0.0) for n in (*"JEPA", "cube", "black", "red", "cup", "bud", "mate", "case")
                 if mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) >= 0}
        self.k = supersample
        size = width * supersample, height * supersample
        self.m = mj.MjModel.from_xml_string(studio_xml(task, poses, *size))
        if self.m.nq != m.nq or [self.m.body(i).name for i in range(self.m.nbody)] != [
            m.body(i).name for i in range(m.nbody)
        ]:
            raise ValueError("Display model does not match the simulated one")
        self.m.body_pos[:] = m.body_pos
        self.m.body_quat[:] = m.body_quat
        self.d = mj.MjData(self.m)
        self.task, self.started = task, False
        self.cam = self._camera()
        self.renderer = mj.Renderer(self.m, height=size[1], width=size[0])

    def _camera(self):
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        look, cam.distance, cam.azimuth, cam.elevation = SHOTS[self.task]
        self.follow = look if isinstance(look, str) else None
        cam.lookat[:] = (0, 0, 0) if self.follow else look
        return cam

    def render(self, d, camera=None):
        self.d.qpos[:] = d.qpos
        self.d.mocap_pos[:] = d.mocap_pos
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)
        mj.mj_camlight(self.m, self.d)
        if self.follow and not camera:
            target = self.d.body(self.follow).xpos
            # Ease toward the object, starting on it.
            self.cam.lookat[:] += (target - self.cam.lookat) * (0.18 if self.started else 1)
            self.started = True
        self.renderer.update_scene(self.d, camera=camera or self.cam)
        img = self.renderer.render()
        k = self.k
        if k == 1:
            return img.copy()
        h, w = img.shape[0] // k, img.shape[1] // k
        return img.reshape(h, k, w, k, 3).mean((1, 3)).round().astype(np.uint8)

    def close(self):
        self.renderer.close()
