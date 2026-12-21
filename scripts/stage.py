"""Assemble the measured module layout in a private build directory."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def materialize(dest, selection=None):
    layout = json.loads((ROOT / "common/layout.json").read_bytes())
    pins = {}
    for line in (ROOT / "common/model.sha256").read_text().splitlines():
        digest, key = line.split("  ", 1)
        if key in pins:
            raise ValueError(f"duplicate entry {key}")
        pins[key] = digest
    if pins.keys() != layout.keys() or len(set(layout.values())) != len(pins):
        raise ValueError("model layout and pinned sources disagree")
    for key in pins if selection is None else selection:
        relative = Path(layout[key])
        if any(p.is_absolute() or ".." in p.parts for p in (relative, Path(key))):
            raise ValueError(f"invalid source path {key}")
        src = ROOT / relative
        if not src.is_file() or src.resolve(strict=True) != src:
            raise ValueError(f"not a regular project file {src}")
        data = src.read_bytes()
        if sha256(data).hexdigest() != pins[key]:
            raise ValueError(f"source differs from the verified model: {relative}")
        if dest is not None:
            out = dest / key
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as stream:
                stream.write(data)


def main(args):
    if args and args[0] == "model":
        with tempfile.TemporaryDirectory(prefix="q38-src-") as directory:
            materialize(Path(directory))
            return subprocess.call(["bash", str(ROOT / "scripts/compile_model.sh"), *args[1:]],
                                   cwd=directory, env=dict(os.environ, Q38_SOURCE_ROOT=str(ROOT)))
    if args and args[0] == "operator" and len(args) >= 3:
        materialize(None if args[1] == "--check" else Path(args[1]), args[2:])
        return 0
    raise SystemExit("expected model [--check] or operator DIR|--check FILE...")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
