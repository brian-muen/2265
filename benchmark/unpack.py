"""Print the exact Python inside main.py without importing or executing it."""

import ast
import re
import sys
import zlib
from pathlib import Path

_WRAPPER_RE = re.compile(
    r"\Aimport zlib;n=(\d+)\n"
    r"for x in map\(ord,r('''|\"\"\")(.+?)\2\):n=n\*139\+x\+13-\(x>13\)if x<128 else n\*19321\+x\n"
    r"exec\(zlib\.decompress\(n\.to_bytes\((\d+)(,'little')?\),-15\)\)\Z",
    re.S,
)


def unpack(source: bytes) -> bytes:
    if b"\x00" in source or b"\r" in source:
        raise ValueError("Forbidden NUL or CR byte")
    text = source.decode("utf-8")
    match = _WRAPPER_RE.match(text)
    if not match:
        raise ValueError("Unexpected policy wrapper")
    tree = ast.parse(text)
    if len(tree.body) != 4:
        raise ValueError("Unexpected top-level statement count")
    n0 = int(match.group(1))
    vals = match.group(3)
    length = int(match.group(4))
    order = "little" if match.group(5) else "big"
    # Verify AST string literal matches regex capture verbatim (prevents quote breakout).
    for_node = tree.body[2]
    if not (
        isinstance(for_node, ast.For)
        and isinstance(for_node.iter, ast.Call)
        and len(for_node.iter.args) == 2
        and isinstance(for_node.iter.args[1], ast.Constant)
        and for_node.iter.args[1].value == vals
    ):
        raise ValueError("Noncanonical payload literal")
    n = n0
    for x in map(ord, vals):
        if x < 128:
            if x == 0 or x == 13:
                raise ValueError("Invalid 1-byte digit")
            n = n * 139 + x + 13 - (x > 13)
        elif 140 <= x <= 1946:
            n = n * 19321 + x
        else:
            raise ValueError("Out-of-range 2-byte digit")
    payload = n.to_bytes(length, order)
    stream = zlib.decompressobj(-15)
    out = stream.decompress(payload)
    if not stream.eof or stream.unused_data:
        raise ValueError("Incomplete stream or trailing data")
    return out


if __name__ == "__main__":
    sys.stdout.buffer.write(unpack((Path(__file__).resolve().parents[1] / "main.py").read_bytes()))
