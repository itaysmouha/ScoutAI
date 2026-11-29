"""Turn SoccerNet GSR-2025 clips into a YOLO dataset for fine-tuning (#26).

Reads only the frames it keeps from the remote split zip with HTTP Range
requests (train.zip is 9.8 GB), and writes:

    <out>/images/<split>/<clip>_<frame>.jpg   resized to 1280 px wide
    <out>/labels/<split>/<clip>_<frame>.txt   one "class cx cy w h" line per box
    <out>/data.yaml

Neighbouring frames at 25 fps are nearly identical, so it keeps every Nth one.
Frames are resized to 1280 px up front because training at imgsz=1280 would
resize them anyway, and this saves decoding 1080p JPEGs every epoch.

Usage (train on "train", validate on "valid"; both splits are game-disjoint
from the eval clips, which come from "test"):
    python -m ml.data.gsr_to_yolo train /tmp/gsr --every 15
    python -m ml.data.gsr_to_yolo valid /tmp/gsr --every 50
"""

import argparse
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from PIL import Image

from ml.data.build_eval_set import HttpFile
from ml.eval.ground_truth import Box, boxes_by_frame

CLASSES = ["player", "goalkeeper", "referee", "ball"]  # "other" people are left out
WIDTH = 1280
ZIP_URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{}.zip"


def yolo_lines(boxes: list[Box], width: int, height: int) -> list[str]:
    """One "class cx cy w h" line per box, as fractions of the frame, clipped to it."""
    lines = []
    for b in boxes:
        if b.cls not in CLASSES:
            continue
        x1, y1 = max(b.x, 0), max(b.y, 0)
        x2, y2 = min(b.x + b.w, width), min(b.y + b.h, height)
        if x2 <= x1 or y2 <= y1:
            continue  # wholly outside the frame
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        w, h = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{CLASSES.index(b.cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def frames_to_keep(labels: dict, every: int) -> list[int]:
    """Frames 1, 1 + every, 1 + 2 * every, ..., skipping any whose people
    aren't labelled: training on those would teach the model to see no one."""
    frames = [
        int(Path(im["file_name"]).stem)
        for im in labels["images"]
        if im["has_labeled_person"]
    ]
    return sorted(f for f in frames if (f - 1) % every == 0)


def clips_in(zf: zipfile.ZipFile) -> list[str]:
    return sorted(
        n.removesuffix("/Labels-GameState.json")
        for n in zf.namelist()
        if n.endswith("/Labels-GameState.json")
    )


def convert(
    zf: zipfile.ZipFile,
    split: str,
    out: Path,
    every: int,
    clip_dirs: list[str] | None = None,
) -> None:
    """Convert clip_dirs (default: every clip in the zip)."""
    images, label_dir = out / "images" / split, out / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for clip_dir in clips_in(zf) if clip_dirs is None else clip_dirs:
        labels = json.loads(zf.read(f"{clip_dir}/Labels-GameState.json"))
        boxes = boxes_by_frame(labels)
        kept = frames_to_keep(labels, every)
        for frame in kept:
            stem = f"{Path(clip_dir).name}_{frame:06d}"
            image = Image.open(io.BytesIO(zf.read(f"{clip_dir}/img1/{frame:06d}.jpg")))
            lines = yolo_lines(boxes[frame], image.width, image.height)
            image.resize((WIDTH, round(WIDTH * image.height / image.width))).save(
                images / f"{stem}.jpg", quality=95
            )
            (label_dir / f"{stem}.txt").write_text("".join(f"{x}\n" for x in lines))
        print(f"{split}/{Path(clip_dir).name}: {len(kept)} frames")
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/valid\n"
        f"names: [{', '.join(CLASSES)}]\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("split", choices=["train", "valid"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--every", type=int, default=15, help="keep every Nth frame")
    parser.add_argument(
        "--clips", type=int, help="only the first N clips (smoke tests)"
    )
    args = parser.parse_args()

    def remote_zip():
        # A small buffer: the kept frames are spread out, so reading further
        # ahead would mostly fetch frames that get skipped.
        url = ZIP_URL.format(args.split)
        return zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=1 << 20))

    # Each frame is a separate Range request, so the time goes on waiting for
    # replies. Eight threads, each with its own zip reader, keep eight in flight.
    clip_dirs = clips_in(remote_zip())[: args.clips]
    groups = [clip_dirs[i::8] for i in range(8) if clip_dirs[i::8]]
    with ThreadPoolExecutor(len(groups)) as pool:
        convert_group = partial(
            convert, split=args.split, out=args.out, every=args.every
        )
        list(pool.map(lambda g: convert_group(remote_zip(), clip_dirs=g), groups))


if __name__ == "__main__":
    main()
