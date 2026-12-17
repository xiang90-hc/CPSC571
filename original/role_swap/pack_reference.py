"""Optional reproducible repack of the two original COCO tests. Never needed on GPU."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile

AXES = ('left_right', 'above_below')
FILES = ('curves.csv', 'patches.csv', 'attributions.npz', 'diagnostics.json', '.done.json')


def pack(source, dest):
    # Do not copy checkpoints, unrelated experiments, images or weights.
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as z:
        for axis in AXES:
            directory = Path(source) / ('coco_' + axis)
            names = ['config.json', 'tasks.jsonl', 'ready.json']
            for line in (directory / 'tasks.jsonl').read_text().splitlines():
                task = json.loads(line)
                if task['movement'] in ('a_move', 'b_move'):
                    names += [f"tasks/{task['task_id']}/{f}" for f in FILES]
            for name in names:
                p = (directory / name).resolve()
                if not p.is_relative_to(directory.resolve()):
                    raise ValueError("Unexpected path")
                z.writestr(zipfile.ZipInfo(axis + '/' + name), p.read_bytes(),
                           compress_type=zipfile.ZIP_DEFLATED, compresslevel=7)
    print(hashlib.sha256(Path(dest).read_bytes()).hexdigest(), dest)


if __name__ == "__main__":
    pack(Path(sys.argv[1]), Path(sys.argv[2]))
