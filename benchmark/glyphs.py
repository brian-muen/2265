"""MJCF box-geom builders for flat uppercase J, E, P, and A blocks (SI meters)."""

import math

# Shared block geometry (XY table plane, +Y top, +X right, local center at origin)
HEIGHT = 0.080
WIDTH = 0.060
THICKNESS = 0.012
STROKE = 0.010
DENSITY = 430

_HZ = THICKNESS / 2
_HS = STROKE / 2

COLORS = {
    "J": (0.18, 0.45, 0.88, 1.0),  # blue
    "E": (0.20, 0.72, 0.36, 1.0),  # green
    "P": (0.86, 0.13, 0.17, 1.0),  # red
    "A": (0.95, 0.80, 0.15, 1.0),  # yellow
}


def _fmt(vals) -> str:
    return " ".join(f"{v:.6f}".rstrip("0").rstrip(".") or "0" for v in vals)


def _box(
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    angle_z: float,
    rgba: tuple[float, float, float, float],
) -> str:
    """Return a single MJCF box geom string; uses quat so it is angle-unit agnostic."""
    quat_attr = ""
    if angle_z:
        half = angle_z / 2
        quat_attr = f' quat="{_fmt((math.cos(half), 0.0, 0.0, math.sin(half)))}"'
    return (
        f'<geom type="box" pos="{_fmt((cx, cy, 0.0))}" '
        f'size="{_fmt((hx, hy, _HZ))}"{quat_attr} '
        f'density="{DENSITY}" rgba="{_fmt(rgba)}"/>'
    )


def _a_legs() -> list[tuple[float, float, float, float, float]]:
    """Angled legs for A, fitting exactly within x in [-0.030, 0.030], y in [-0.040, 0.040]."""
    theta = math.atan2(0.020, HEIGHT)  # ~14.04 deg tilt; keeps wide clearance above crossbar
    hl = (HEIGHT / 2 - _HS * math.sin(theta)) / math.cos(theta)
    cx = WIDTH / 2 - hl * math.sin(theta) - _HS * math.cos(theta)
    return [
        (cx, 0.0, _HS, hl, +theta),  # right leg
        (-cx, 0.0, _HS, hl, -theta),  # left leg
    ]


def _arc(cx, cy, radius, start, stop, n=12) -> list[tuple[float, float, float, float, float]]:
    """Curved stroke made of short overlapping boxes along a circle."""
    step = (stop - start) / n
    hl = (radius + _HS) * math.tan(abs(step) / 2)
    return [
        (cx + radius * math.cos(a), cy + radius * math.sin(a), _HS, hl, a)
        for a in (start + (k + 0.5) * step for k in range(n))
    ]


# Each entry is (cx, cy, hx, hy, angle_z).
# J, E, P share a clear X-pinch across their vertical stem at local y=+0.017
# (y in [+0.011, +0.023] pad, 7 mm fingers + 3 mm gap per side).
# A has a horizontal crossbar at y=-0.007 for a clear Y-pinch at x=0
# (10 mm wide, 5 mm thick fingers + 3 mm gap per side).
_SHAPES: dict[str, list[tuple[float, float, float, float, float]]] = {
    "J": [
        (0.025, 0.015, _HS, 0.025, 0.0),  # right vertical stem (x in [+0.020, +0.030])
        *_arc(0.0, -0.010, 0.025, 0.0, -math.pi),  # round hook, open at the upper left
    ],
    "E": [
        (-0.025, 0.0, _HS, 0.040, 0.0),  # left vertical stem (x in [-0.030, -0.020])
        (0.005, 0.035, 0.025, _HS, 0.0),  # top bar
        (0.0, 0.0, 0.020, _HS, 0.0),  # middle bar (y in [-0.005, +0.005])
        (0.005, -0.035, 0.025, _HS, 0.0),  # bottom bar
    ],
    "P": [
        (-0.025, 0.0, _HS, 0.040, 0.0),  # left vertical stem (x in [-0.030, -0.020])
        (-0.00625, 0.035, 0.01375, _HS, 0.0),  # top bar
        (-0.00625, 0.0, 0.01375, _HS, 0.0),  # middle bar (bowl bottom, y in [-0.005, +0.005])
        *_arc(0.0075, 0.0175, 0.0175, math.pi / 2, -math.pi / 2),  # round bowl
    ],
    "A": [
        *_a_legs(),
        (0.0, 0.035, 0.0106, _HS, 0.0),  # flat apex cap (y in [+0.030, +0.040])
        (0.0, -0.007, 0.015, _HS, 0.0),  # horizontal crossbar (y in [-0.012, -0.002])
    ],
}


def glyph(name: str) -> str:
    """Return MJCF box <geom> elements for uppercase letter J, E, P, or A."""
    key = name.upper()
    if key not in _SHAPES:
        raise ValueError(f"Unsupported glyph {name!r}; expected one of J, E, P, A")
    rgba = COLORS[key]
    return "\n".join(_box(*spec, rgba) for spec in _SHAPES[key])
