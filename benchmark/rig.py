"""MJCF for dual AgileX PiPER 6-DOF arms (MuJoCo Menagerie), table, and props."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from math import cos, pi, sin, tan
from pathlib import Path

from .glyphs import glyph

ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "agilex_piper"
PIPER_XML = ASSETS_DIR / "piper.xml"
MESH_DIR = (ASSETS_DIR / "assets").resolve()

# Dual AgileX PiPER base mounts (world XY in metres, facing +Y).
BASE_POS = ((-0.22, -0.26, 0.0), (0.22, -0.26, 0.0))
BASE_YAW = 1.5707963267948966

# Parked joint targets (6 arm joints + gripper opening in metres) tucked at front corners.
PARK_Q = (
    (0.55, 0.28, -0.50, 0.0, 0.35, 0.0, 0.035),
    (-0.55, 0.28, -0.50, 0.0, 0.35, 0.0, 0.035),
)

# Simulation-specific position gains. The stock finger kp of 40 at 35 mm
# travel commands at most 1.4 N. These gains have not been validated on hardware.
SERVO_GAINS = {
    "joint1": ("400", "14"),
    "joint2": ("400", "14"),
    "joint3": ("400", "14"),
    "joint4": ("240", "9"),
    "joint5": ("200", "7"),
    "joint6": ("160", "5"),
    "gripper": ("1800", "20"),
}

_PIPER_ROOT = ET.parse(PIPER_XML).getroot()


# Props in metres. The case has two square wells of half width WELL, SLOT either side of its centre.
SLOT, WELL = 0.015, 0.0045
CASE_X, CASE_Y, HINGE_Z = 0.029, 0.012, 0.0445
CUP_R, CUP_WALL, CUP_H = 0.033, 0.003, 0.088
# Where the person's hand waits, under the table and out of sight.
HAND_AWAY = (0.0, -0.3, -0.6)

# The demonstration's arms are black with white camera housings.
ARM_COLORS = {
    "gray_mat": ".17 .18 .20 1",
    "light_gray_mat": ".42 .44 .47 1",
    "light_medium_gray_mat": ".36 .38 .41 1",
    "dark_gray_mat": ".07 .075 .085 1",
    "darker_gray_mat": ".10 .105 .115 1",
    "white_mat": ".80 .82 .85 1",
    "red_mat": ".10 .72 .68 1",
    "black_mat": ".05 .053 .06 1",
    "light_blue": ".30 .32 .36 1",
}


def vec(*values) -> str:
    return " ".join(map(str, values))


def xyz(p: complex, z: float) -> str:
    return vec(p.real / 1000, p.imag / 1000, z / 1000)


def box(size: str, pos: str, color: str, mass=None, extra: str = "") -> str:
    weight = "" if mass is None else f'mass="{mass}"'
    return f'<geom type="box" size="{size}" pos="{pos}" rgba="{color} 1" {weight} {extra}/>'


def _prefix_arm(index: int) -> ET.Element:
    pfx = "L_" if index == 0 else "R_"
    base_src = _PIPER_ROOT.find("worldbody").find("body")
    body = copy.deepcopy(base_src)
    body.set("pos", vec(*BASE_POS[index]))
    body.set("euler", f"0 0 {BASE_YAW}")
    for el in body.iter():
        if "name" in el.attrib:
            el.set("name", pfx + el.attrib["name"])
    for b in body.iter("body"):
        name = b.get("name")
        if name == pfx + "link6":
            # Wrist camera on back of link6 looking forward/down between fingers (12° inward tilt).
            ET.SubElement(
                b,
                "camera",
                {
                    "name": f"wrist{index}",
                    "pos": "-0.062 0 0.032",
                    "xyaxes": "0 -1 0 -0.9781476 0 0.2079117",
                    "fovy": "52",
                },
            )
            # Visual-only white RealSense-style housing mounted on link6.
            ET.SubElement(
                b,
                "geom",
                {
                    "type": "box",
                    "size": "0.011 0.022 0.009",
                    "pos": "-0.056 0 0.026",
                    "rgba": "0.94 0.95 0.97 1",
                    "contype": "0",
                    "conaffinity": "0",
                    "mass": "0",
                    "group": "2",
                },
            )
        elif name in (pfx + "link7", pfx + "link8"):
            # Rubberized fingertip contact properties while keeping Menagerie box geometry.
            box_geoms = [g for g in b.findall("geom") if g.get("type") == "box"]
            for idx, g in enumerate(box_geoms):
                g.set("name", f"{pfx}pad{'7' if name.endswith('7') else '8'}_{idx}")
                # Rubber flattens around round parts, so it resists twisting and rocking too.
                g.set("friction", "1.6 0.005 0.002")
                g.set("condim", "6")
                g.set("priority", "2")
    return body


def part(name: str, point: complex, z: float, yaw: float, content: str, free: bool = True) -> str:
    joint = "<freejoint/>" if free else ""
    return f'<body name="{name}" pos="{xyz(point, z)}" euler="0 0 {yaw}">{joint}{content}</body>'


def skin(kind: str, size: str, pos: str, color: str, extra: str = "") -> str:
    """Drawn but massless and without contacts. Cameras and viewers both see it."""
    return (
        f'<geom type="{kind}" size="{size}" pos="{pos}" rgba="{color} 1" material="gloss" '
        f'mass="0" contype="0" conaffinity="0" group="2" {extra}/>'
    )


def mesh_skin(mesh: str, pos: str, color: str) -> str:
    return (
        f'<geom type="mesh" mesh="{mesh}" pos="{pos}" rgba="{color} 1" material="gloss" '
        f'mass="0" contype="0" conaffinity="0" group="2"/>'
    )


# Collision shapes that have a smoother drawn counterpart.
SOLID = 'group="3"'
# Glossy plastic on plastic.
SLICK = SOLID + ' priority="1" friction=".2 .001 .0001"'
ALONG_Y = f'euler="{pi / 2} 0 0"'
# Rolling resistance, so round props come to rest.
ROUND = 'condim="6" friction=".65 .002 .0006"'
WHITE, INK = ".96 .96 .95", {"black": ".06 .065 .075", "red": ".86 .07 .11"}


def outline(hx: float, hy: float, radius: float, steps: int = 10) -> list[tuple[float, float]]:
    cx, cy = hx - radius, hy - radius
    return [
        (sx * cx + radius * cos(a), sy * cy + radius * sin(a))
        for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))
        for a in [(k + j / steps) * pi / 2 for j in range(steps + 1)]
    ]


def loft(name: str, rings) -> ET.Element:
    """Mesh through a loop of rounded rectangles (hx, hy, corner radius, z[, x offset])."""
    pts = [
        (x + (ring[4] if len(ring) > 4 else 0), y, ring[3])
        for ring in rings
        for x, y in outline(*ring[:3])
    ]
    n, k = len(outline(1, 1, 0.5)), len(rings)
    faces = []
    for r in range(k):
        for i in range(n):
            p, q = r * n + i, r * n + (i + 1) % n
            u, v = ((r + 1) % k) * n + i, ((r + 1) % k) * n + (i + 1) % n
            faces += [(p, q, v), (p, v, u)]
    return ET.Element(
        "mesh",
        {
            "name": name,
            "inertia": "shell",
            "vertex": " ".join(f"{c:.6f}" for p in pts for c in p),
            "face": " ".join(str(i) for f in faces for i in f),
        },
    )


def slab(hx, hy, radius, z0, z1, bevel):
    """Closed rounded block as loft rings."""
    e = 1e-5
    return [
        (e, e, e / 2, z0),
        (hx - bevel, hy - bevel, radius - bevel, z0),
        (hx, hy, radius, z0 + bevel),
        (hx, hy, radius, z1 - bevel),
        (hx - bevel, hy - bevel, radius - bevel, z1),
        (e, e, e / 2, z1),
    ]


def prop_meshes() -> list[ET.Element]:
    r, t, h, b = CUP_R, CUP_WALL, CUP_H, 0.0009
    circle = lambda q, z: (q, q, q * 0.99999, z)
    return [
        loft(
            "cup_mesh",
            [circle(1e-5, 0), circle(r + t - b, 0), circle(r + t, b), circle(r + t, h - b),
             circle(r + t - b, h), circle(r + b, h), circle(r, h - b), circle(r, 0.003), circle(1e-5, 0.003)],
        ),
        loft("case_mesh", slab(CASE_X, CASE_Y, 0.0095, 0, 0.0300, 0.0015)),
        loft(
            "rim_mesh",
            [(CASE_X, CASE_Y, 0.0095, 0.028), (CASE_X, CASE_Y, 0.0095, 0.0335),
             (CASE_X - 0.0006, CASE_Y - 0.0006, 0.0089, 0.034), (CASE_X - 0.0012, CASE_Y - 0.0012, 0.0083, 0.034),
             (CASE_X - 0.0018, CASE_Y - 0.0018, 0.0077, 0.0335), (CASE_X - 0.0018, CASE_Y - 0.0018, 0.0077, 0.028)],
        ),
        loft("lid_mesh", slab(CASE_X, CASE_Y, 0.0095, 0, 0.0030, 0.0012)),
        loft("dock_mesh", slab(0.045, 0.034, 0.006, 0, 0.0020, 0.0006)),
    ]


def cubies(layers, end: int, end_color: str, y0: float) -> str:
    """Rubik's stickers. `layers` are Y centres in cube coordinates, `end` is the outer Y side."""
    pitch, half, lift = 0.019, 0.0083, 0.0286
    cells, out = (-pitch, 0, pitch), ""
    for y in layers:
        for t in cells:
            for color, sign, axis in (
                (".98 .83 .05", 1, 2), (".95 .95 .93", -1, 2),
                (".80 .08 .12", 1, 0), (".98 .43 .04", -1, 0),
            ):
                pos, size = [t, y - y0, t], [half] * 3
                pos[axis], size[axis] = sign * lift, 0.0003
                out += skin("box", vec(*size), vec(*pos), color)
    for x in cells:
        for z in cells:
            out += skin("box", vec(half, 0.0003, half), vec(x, end * lift - y0, z), end_color)
    return out


def marker(ink: str) -> str:
    """16 mm by 130 mm whiteboard marker, cap at +Y."""
    out = f'<geom type="cylinder" size=".008 .065" {ALONG_Y} mass=".018" {ROUND} {SOLID}/>'
    for r, half, y, color in (
        (".0077", ".0455", "-.0155", WHITE), (".008", ".0165", ".0465", ink), (".0072", ".001", ".064", ink),
        (".0078", ".006", "-.010", ink), (".0078", ".001", ".001", ink), (".0079", ".003", "-.062", ink),
    ):
        out += skin("cylinder", f"{r} {half}", f"0 {y} 0", color, ALONG_Y)
    return out


def cup() -> str:
    """Free-standing round cup. MuJoCo contacts need convex parts, so the wall is a ring of boxes."""
    n, color = 24, ".45 .72 .58"
    out = f'<geom type="cylinder" size="{CUP_R + CUP_WALL} .0015" pos="0 0 .0015" mass=".06" {SOLID}/>'
    mid, half = CUP_R + CUP_WALL / 2, (CUP_R + CUP_WALL) * tan(pi / n)
    for k in range(n):
        a = 2 * pi * k / n
        out += box(
            vec(CUP_WALL / 2, half, CUP_H / 2),
            vec(mid * cos(a), mid * sin(a), CUP_H / 2),
            color, 0.19 / n, f'euler="0 0 {a}" {SOLID}',
        )
    return out + mesh_skin("cup_mesh", "0 0 0", color)


def earbud() -> str:
    """Round 14 mm head at the origin, stem along -Y."""
    white, dark = ".97 .97 .98", ".08 .08 .09"
    out = f'<geom type="sphere" size=".007" rgba="{white} 1" material="gloss" mass=".004" {ROUND}/>'
    out += (
        f'<geom type="capsule" size=".0025 .0115" pos="0 -.016 0" {ALONG_Y} rgba="{white} 1" '
        f'material="gloss" mass=".001" {ROUND}/>'
    )
    out += skin("ellipsoid", ".0028 .0018 .0006", "0 .002 .0065", dark)
    return out + skin("cylinder", ".00256 .0008", "0 -.0265 0", ".70 .72 .75", ALONG_Y)


def case() -> str:
    """Two-slot charging case fixed in a dock, with a rim, rear hinge and lid."""
    white, seam = ".90 .91 .93", ".60 .62 .66"
    out = ""
    # Walls around two square wells, then the rim and the hinge wall.
    side, rim = (CASE_X - SLOT - WELL) / 2, 0.0009
    parts = [
        (CASE_X, (CASE_Y - WELL) / 2, 0.015, 0, s * (CASE_Y + WELL) / 2, 0.015) for s in (-1, 1)
    ]
    parts += [(side, WELL, 0.015, s * (CASE_X - side), 0, 0.015) for s in (-1, 1)]
    parts += [(SLOT - WELL, WELL, 0.015, 0, 0, 0.015)]
    parts += [(CASE_X - 0.008, rim, 0.002, 0, -CASE_Y + rim, 0.032)]
    parts += [(rim, CASE_Y - 0.008, 0.002, s * (CASE_X - rim), 0, 0.032) for s in (-1, 1)]
    parts += [(CASE_X - 0.008, 0.001, HINGE_Z / 2 - 0.015, 0, CASE_Y - 0.001, HINGE_Z / 2 + 0.015)]
    for hx, hy, hz, x, y, z in parts:
        out += box(vec(hx, hy, hz), vec(x, y, z), white, None, SLICK)
    out += mesh_skin("dock_mesh", "0 0 0", ".33 .33 .35")
    out += mesh_skin("case_mesh", "0 0 0", white) + mesh_skin("rim_mesh", "0 0 0", white)
    for s in (-1, 1):
        out += skin("box", vec(WELL, WELL, 0.0002), vec(s * SLOT, 0, 0.0300), ".10 .10 .12")
    out += skin("box", vec(CASE_X - 0.008, 0.001, HINGE_Z / 2 - 0.015), vec(0, CASE_Y - 0.001, HINGE_Z / 2 + 0.015), white)
    out += skin("cylinder", ".0009 .0002", f"0 {-CASE_Y - 0.0001} .019", ".20 .85 .45", ALONG_Y)
    lid = box(vec(CASE_X, CASE_Y, 0.0015), f"0 {-CASE_Y} .0015", white, 0.010, SOLID)
    lid += box(vec(CASE_X - 0.008, rim, 0.002), vec(0, -2 * CASE_Y + rim, -0.002), white, 0.001, SOLID)
    lid += mesh_skin("lid_mesh", f"0 {-CASE_Y} 0", white)
    lid += skin("box", vec(CASE_X - 0.008, rim, 0.002), vec(0, -2 * CASE_Y + rim, -0.002), white)
    lid += skin("cylinder", ".0012 .009", "0 0 0", seam, f'euler="0 {pi / 2} 0"')
    return out + f"""
      <body name="lid" pos="0 {CASE_Y} {HINGE_Z}">
        <joint name="lid" type="hinge" axis="-1 0 0" range="0 1.85" damping=".00008"/>
        {lid}</body>"""


def hand() -> str:
    """A person's right hand and sleeve reaching in from the far side of the table.

    The origin is the pinch point. It is visible to every camera but makes no
    contacts, and it carries the block by prescribed motion.
    """
    flesh, sleeve = ".86 .64 .52", ".20 .42 .50"
    out = ""

    def limb(color, radius, *points):
        nonlocal out
        for p, q in zip(points, points[1:]):
            out += (
                f'<geom type="capsule" size="{radius}" fromto="{vec(*p, *q)}" rgba="{color} 1" '
                f'mass="0" contype="0" conaffinity="0" group="2"/>'
            )

    for x, y, r in ((0.014, 0, 0.0078), (-0.005, 0.002, 0.0082), (-0.024, 0.008, 0.0078), (-0.041, 0.018, 0.0068)):
        limb(flesh, r, (x, y, 0.010), (x, y + 0.016, 0.036), (0.9 * x, y + 0.050 - 0.3 * y, 0.052), (0.8 * x, 0.082, 0.050))
    limb(flesh, 0.0092, (0.024, -0.006, 0.010), (0.040, 0.022, 0.030), (0.034, 0.062, 0.042), (0.014, 0.100, 0.048))
    for x in (-0.026, -0.010, 0.008):
        limb(flesh, 0.0145, (x, 0.082, 0.047), (0.5 * x - 0.004, 0.135, 0.050))
    limb(flesh, 0.024, (-0.006, 0.135, 0.051), (-0.006, 0.190, 0.060))
    limb(sleeve, 0.034, (-0.006, 0.190, 0.061), (-0.012, 0.62, 0.17))
    return f'<body name="hand" mocap="true" pos="{vec(*HAND_AWAY)}">{out}</body>'


def props(task: str, poses: dict) -> str:
    def prop(name: str, z: float, geoms: str, free: bool = True) -> str:
        p, a = poses[name]
        return part(name, p, z, a, geoms, free)

    if task.startswith("jepa"):
        letters = "".join(prop(n, 6, glyph(n)) for n in "JEPA")
        return letters + (hand() if task == "jepa_perturbation" else "")
    if task == "cube_turn":
        black = ".03 .03 .035"
        base = box(".0285 .019 .0285", "0 -.0095 0", black, 0.056, SOLID)
        base += skin("box", ".0284 .0188 .0284", "0 -.0095 0", black)
        base += cubies((-0.019, 0), -1, ".04 .60 .27", 0)
        face = box(".0285 .0095 .0285", "0 0 0", black, 0.028, SOLID)
        face += skin("box", ".0284 .0093 .0284", "0 0 0", black)
        face += cubies((0.019,), 1, ".04 .28 .78", 0.019)
        return prop(
            "cube",
            28.5,
            base
            + f"""
            <body name="face" pos="0 .019 0">
              <joint name="turn" type="hinge" axis="0 1 0" frictionloss=".003" damping=".0004"/>
              {face}</body>""",
        )
    if task == "marker_insertion":
        return prop("cup", 0, cup()) + "".join(prop(n, 8, marker(INK[n])) for n in ("black", "red"))
    if task != "airpods_insertion":
        raise ValueError(task)
    # "mate" is the earbud already seated in one of the slots.
    return prop("bud", 7, earbud()) + prop("mate", 36, earbud()) + prop("case", 0, case(), False)


def xml(task: str, poses: dict) -> str:
    root = ET.Element("mujoco", {"model": f"dual_piper_{task}"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": str(MESH_DIR)})
    ET.SubElement(
        root,
        "option",
        {
            "timestep": "0.002",
            "integrator": "implicitfast",
            "cone": "elliptic",
            "impratio": "10",
            "iterations": "25",
        },
    )

    defaults = copy.deepcopy(_PIPER_ROOT.find("default"))
    ET.SubElement(
        defaults,
        "geom",
        {"friction": "0.65 0.002 0.0001", "solref": "0.005 1", "solimp": "0.95 0.99 0.001"},
    )
    root.append(defaults)

    assets = copy.deepcopy(_PIPER_ROOT.find("asset"))
    ET.SubElement(
        assets,
        "material",
        {
            "name": "table_mat",
            # White table, or the blue cloth used for the earbud demonstration.
            "rgba": ".13 .33 .66 1" if task == "airpods_insertion" else ".88 .87 .86 1",
            "specular": "0",
            "shininess": "0",
        },
    )
    ET.SubElement(assets, "material", {"name": "gloss", "specular": ".3", "shininess": ".5"})
    for mat in assets.findall("material"):
        if mat.get("name") in ARM_COLORS:
            mat.set("rgba", ARM_COLORS[mat.get("name")])
    assets.extend(prop_meshes())
    root.append(assets)

    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", {"offwidth": "1440", "offheight": "800"})
    ET.SubElement(vis, "quality", {"offsamples": "4"})

    wb = ET.SubElement(root, "worldbody")
    # Head camera on a post behind the arms, looking 45 degrees down across the table.
    # The pose is estimated from INTACT-Zero's 320x240 head view: the far table edge sits
    # near row 55, the finished letters near row 210, and a 57 mm cube is about 25 px wide.
    ET.SubElement(
        wb,
        "camera",
        {"name": "head", "pos": "0 -0.42 0.65", "euler": f"{pi / 4} 0 0", "fovy": "43"},
    )
    ET.SubElement(wb, "light", {"pos": "0 -0.25 1.25"})
    ET.SubElement(
        wb,
        "geom",
        {
            "name": "table",
            "type": "plane",
            "size": "0.75 0.55 0.02",
            "material": "table_mat",
        },
    )
    # Grey booth walls behind and beside the table, visual only.
    for name, size, pos in (
        ("wall_back", ".80 .01 .6", "0 .57 .56"),
        ("wall_left", ".01 .60 .6", "-.79 -.02 .56"),
        ("wall_right", ".01 .60 .6", ".79 -.02 .56"),
    ):
        ET.SubElement(
            wb,
            "geom",
            {
                "name": name, "type": "box", "size": size, "pos": pos, "rgba": ".50 .52 .49 1",
                "contype": "0", "conaffinity": "0",
            },
        )
    for i in range(2):
        wb.append(_prefix_arm(i))

    prop_wrapper = ET.fromstring(f"<props>{props(task, poses)}</props>")
    for child in prop_wrapper:
        wb.append(child)

    contact = ET.SubElement(root, "contact")
    eq = ET.SubElement(root, "equality")
    act = ET.SubElement(root, "actuator")
    for pfx in ("L_", "R_"):
        ET.SubElement(contact, "exclude", {"body1": pfx + "base_link", "body2": pfx + "link1"})
        ET.SubElement(
            eq,
            "joint",
            {"joint1": pfx + "joint8", "joint2": pfx + "joint7", "polycoef": "0 -1 0 0 0"},
        )
        for a in _PIPER_ROOT.find("actuator"):
            a2 = copy.deepcopy(a)
            base_name = a2.get("name")
            a2.set("name", pfx + base_name)
            a2.set("joint", pfx + a2.get("joint"))
            kp, kv = SERVO_GAINS[base_name]
            a2.set("kp", kp)
            a2.set("kv", kv)
            if base_name == "gripper":
                a2.set("forcerange", "-16 16")
            act.append(a2)

    return ET.tostring(root, encoding="unicode")
