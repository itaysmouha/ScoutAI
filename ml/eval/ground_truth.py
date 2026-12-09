"""Load ground truth: SoccerNet GSR (Labels-GameState.json) for one eval clip, or a
SoccerTrack v2 MOT file (#79)."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Box:
    track_id: int
    cls: str  # player | goalkeeper | referee | ball
    team: str | None  # left | right; None for referees and the ball
    x: float  # top-left corner and size, in pixels
    y: float
    w: float
    h: float


def load_clip(clip_dir: str | Path) -> dict[int, list[Box]]:
    """Map frame number (1-based, as in img1/000001.jpg) to the boxes in that frame."""
    return boxes_by_frame(
        json.loads((Path(clip_dir) / "Labels-GameState.json").read_text())
    )


def load_mot(path: str | Path) -> dict[int, list[Box]]:
    """Map frame (1-based, like the rest of the repo) to boxes from SoccerTrack v2's
    mot/<match>.txt, the MOTChallenge format with 0-based frames of the 4-minute
    clip mot/clips/<match>.mp4. Its boxes are the 22 players and goalkeepers only
    (no referees, no ball) with no role or team, so each is a "person", the class
    the detection scorer merges all roles into."""
    frames: dict[int, list[Box]] = defaultdict(list)
    with open(path, newline="") as f:
        for frame, track_id, x, y, w, h, *_ in csv.reader(f):
            frames[int(frame) + 1].append(
                Box(
                    int(track_id),
                    "person",
                    None,
                    float(x),
                    float(y),
                    float(w),
                    float(h),
                )
            )
    return dict(frames)


def boxes_by_frame(labels: dict) -> dict[int, list[Box]]:
    """The same, from an already-parsed Labels-GameState.json."""
    classes = {
        c["id"]: c["name"]
        for c in labels["categories"]
        if c["supercategory"] == "object"
    }
    frame_of = {
        im["image_id"]: int(Path(im["file_name"]).stem) for im in labels["images"]
    }
    frames: dict[int, list[Box]] = {n: [] for n in frame_of.values()}
    for a in labels["annotations"]:
        if a["supercategory"] != "object":
            continue  # pitch-line annotations; not needed for detection/tracking/team eval
        b = a["bbox_image"]
        frames[frame_of[a["image_id"]]].append(
            Box(
                a["track_id"],
                classes[a["category_id"]],
                a["attributes"].get("team"),
                b["x"],
                b["y"],
                b["w"],
                b["h"],
            )
        )
    return frames
