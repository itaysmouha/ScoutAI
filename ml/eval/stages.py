"""Pipeline stages the eval harness can score.

A stage takes an eval clip's folder and returns its predictions for each frame.
#25 (COCO YOLO) and #30 (ByteTrack) add their stages to STAGES.
"""

import hashlib
import os
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path

from ml.eval.data import CACHE
from ml.eval.ground_truth import load_clip

COCO_IDS = {0: "person", 32: "ball"}  # COCO's "person" and "sports ball"
MODELS = CACHE.parent / "models"
# The #26 fine-tune's best.pt. Pinned, so a later training run can't silently
# change what football1280 scores.
FOOTBALL_WEIGHTS = "models/gsr-yolo26m-1280/20261130T033010Z/best.pt"
FOOTBALL_SHA256 = "a9bee0b933aa9b07e7cb52da1ea3dd75d346f16f02257300912d679498e4e90b"
# Boxes overlapping more than this are one object seen twice (tracking only).
SAME_OBJECT_IOU = 0.7
# track() settings tuned on the tune split (#31): HOTA 0.538 -> 0.594 there,
# 0.540 -> 0.582 on the eval split. A box from 0.17 extends a track and one
# from 0.39 starts one. Low = high turns ByteTrack's second, low-score pass
# off, as every top trial did. A match needs only IoU 0.1 (match_thresh is
# 1 - IoU), likely because the camera pans and the Kalman filter can't see it.
# The buffer is in frames: 145 is 5.8 s at the clips' 25 fps; longer changed nothing.
TUNED_TRACKER = {
    "track_high_thresh": 0.17,
    "track_low_thresh": 0.17,
    "new_track_thresh": 0.39,
    "track_buffer": 145,
    "match_thresh": 0.9,
    "fuse_score": False,
    "same_object_iou": 0.75,
}
# camera_cuts() threshold (#33), picked on the tune split: the clips spliced
# at 4 points per pair (120 cuts, 24 between two clips of one game), from the
# JPEGs and from H.264. Real frames broke at most 0.18, cuts at least 0.90;
# 0.4 is about the geometric mean (0.404).
CUT_BREAK = 0.4


@dataclass(frozen=True)
class Pred:
    cls: str  # player | goalkeeper | referee | ball, or person for role-blind stages
    score: float
    x: float  # top-left corner and size, in pixels
    y: float
    w: float
    h: float
    track_id: int | None = None  # set by tracking stages
    team: str | None = None  # left | right; set by team-assignment stages


Stage = Callable[[Path], dict[int, list[Pred]]]


def oracle(clip_dir: Path) -> dict[int, list[Pred]]:
    """Return the ground truth as predictions, so every metric should be 1.0."""
    return {
        frame: [Pred(b.cls, 1.0, b.x, b.y, b.w, b.h, b.track_id, b.team) for b in boxes]
        for frame, boxes in load_clip(clip_dir).items()
    }


def coco(clip_dir: Path, imgsz: int, **predict) -> dict[int, list[Pred]]:
    """Pretrained COCO yolo26m: it finds people and balls but knows no football
    roles."""
    MODELS.mkdir(parents=True, exist_ok=True)
    weights = MODELS / "yolo26m.pt"  # Ultralytics downloads it on first use
    return detect(clip_dir, weights, imgsz, COCO_IDS, classes=list(COCO_IDS), **predict)


def football(
    clip_dir: Path, imgsz: int, one_ball: bool = False, **predict
) -> dict[int, list[Pred]]:
    """yolo26m fine-tuned on SoccerNet GSR (#26) to find players, goalkeepers,
    referees and the ball. NMS is per class, as for coco: agnostic NMS gave the
    same person and ball AP but lower goalkeeper and referee AP, because it
    drops a person's second-choice role box. one_ball keeps only each frame's
    best ball (#27)."""
    frames = detect(clip_dir, football_weights(), imgsz, **predict)
    return {f: top_ball(ps) for f, ps in frames.items()} if one_ball else frames


def football_weights() -> Path:
    """The pinned #26 weights in .cache/models. The worker uses them too, so it
    runs the model the eval scored."""
    weights = MODELS / FOOTBALL_WEIGHTS.removeprefix("models/")
    if not weights.exists():  # first use needs AWS credentials and S3_BUCKET
        import boto3

        weights.parent.mkdir(parents=True, exist_ok=True)
        boto3.client("s3").download_file(
            os.environ["S3_BUCKET"], FOOTBALL_WEIGHTS, str(weights)
        )
        if hashlib.sha256(weights.read_bytes()).hexdigest() != FOOTBALL_SHA256:
            weights.unlink()
            raise RuntimeError(
                f"{FOOTBALL_WEIGHTS} in S3 doesn't match its pinned SHA-256"
            )
    return weights


def pick_device() -> str | int:
    """Apple GPU, then NVIDIA GPU, then CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return 0 if torch.cuda.is_available() else "cpu"


def top_ball(preds: list[Pred]) -> list[Pred]:
    """Keep every non-ball box and only the highest-scoring ball, since there is
    one ball in play. On the tune split this raised ball recall at 85% precision
    because false balls that score below the real one in its frame drop out."""
    balls = [p for p in preds if p.cls == "ball"]
    if not balls:
        return preds
    return [p for p in preds if p.cls != "ball"] + [max(balls, key=lambda p: p.score)]


def detect(
    clip_dir: Path,
    weights: Path,
    imgsz: int,
    names: dict[int, str] | None = None,
    classes: list[int] | None = None,
    **predict,
) -> dict[int, list[Pred]]:
    """Run a YOLO model over the clip's frames. conf=0.001 keeps almost every
    box, so mAP sees the whole precision-recall curve rather than only the
    confident detections. names maps class ids to Pred classes (default: the
    model's own names); classes keeps only those ids (default: all). predict
    passes extra Ultralytics predict settings (e.g. iou, max_det) for tuning."""
    from ultralytics import YOLO  # heavy, and only these stages need it

    results = YOLO(weights).predict(
        clip_dir / "img1",
        stream=True,
        conf=0.001,
        imgsz=imgsz,
        device=pick_device(),
        classes=classes,
        verbose=False,
        **predict,
    )
    return {
        int(Path(r.path).stem): yolo_preds(r.boxes, names or r.names) for r in results
    }


def yolo_preds(boxes, names: dict[int, str]) -> list[Pred]:
    """Ultralytics boxes (corner coordinates, class ids) to Preds."""
    return [
        Pred(names[int(c)], s, x1, y1, x2 - x1, y2 - y1)
        for (x1, y1, x2, y2), s, c in zip(
            boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
        )
    ]


def track(
    frames: dict[int, list[Pred]],
    images: Callable | None = None,
    tracker: str = "bytetrack",
    cuts: Iterable[int] = (),
    **settings,
) -> dict[int, list[Pred]]:
    """Give each box a ByteTrack ID (#30), with Ultralytics' bytetrack.yaml: a
    box from 0.25 starts or extends a track, one from 0.1 can only extend one
    (so a half-hidden player keeps their ID), and a lost track is dropped after
    30 frames. settings override those yaml values and same_object_iou, for
    tuning (#31). Frames are numbered from 1, and missing frames count as frames
    with no boxes, so lost tracks age by real time. Returns the detected boxes,
    not the Kalman filter's estimates. Boxes no track claimed are dropped, and
    so is the first box of a track that starts after frame 1: ByteTrack only
    confirms it when its second box matches, so one-frame false positives
    never get an ID.

    tracker="botsort" (#32) adds to ByteTrack camera-motion compensation and,
    with with_reid, appearance matching, both of which need images: frame
    number -> BGR image.

    cuts are the frames that start a new camera shot (#33, camera_cuts()).
    Each one starts the tracker afresh, as at frame 1, so no ID spans a cut:
    the same spot in another shot is usually someone else."""
    import numpy as np
    import torch
    from torchvision.ops import nms
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg = YAML.load(check_yaml(f"{tracker}.yaml")) | {"same_object_iou": SAME_OBJECT_IOU}
    if unknown := settings.keys() - cfg.keys():
        raise TypeError(f"unknown tracker settings: {sorted(unknown)}")
    cfg |= settings
    mot = TRACKER_MAP[tracker](IterableSimpleNamespace(**cfg))
    tracked, cuts, offset, top = {}, set(cuts), 0, 0
    for f in range(1, max(frames, default=0) + 1):
        if f in cuts:
            # reset() also restarts IDs at 1, so shift the new shot's IDs past
            # every ID used so far.
            mot.reset()
            offset = top
        preds = frames.get(f, [])
        xyxy = [[p.x, p.y, p.x + p.w, p.y + p.h] for p in preds]
        # Per-class NMS (#26) can leave a player and a referee box on one
        # person. ByteTrack ignores classes, so keep only the best of boxes
        # that overlap this much, or the second would start a ghost track.
        keep = nms(
            torch.tensor(xyxy, dtype=torch.float).reshape(-1, 4),
            torch.tensor([p.score for p in preds], dtype=torch.float),
            cfg["same_object_iou"],
        ).tolist()
        boxes = np.array([[*xyxy[i], preds[i].score, 0] for i in keep]).reshape(-1, 6)
        img = images(f) if images else None
        out = mot.update(Boxes(boxes, orig_shape=(0, 0)), img)  # shape unused
        # A row is x1, y1, x2, y2, track id, score, class, index into boxes
        tracked[f] = [
            replace(preds[keep[int(r[7])]], track_id=int(r[4]) + offset) for r in out
        ]
        top = max([top, *(p.track_id for p in tracked[f])])
    return tracked


def clip_images(clip_dir: Path) -> Callable:
    """Frame number -> the clip's BGR image, for track(tracker="botsort").
    Raises on a missing frame rather than return None, which would turn off
    camera-motion compensation for that frame without a warning."""
    import cv2

    def read(f: int):
        path = clip_dir / "img1" / f"{f:06d}.jpg"
        if (img := cv2.imread(str(path))) is None:
            raise FileNotFoundError(path)
        return img

    return read


def motion_breaks(images: Iterable) -> Iterator[float]:
    """How much each BGR image breaks from the one before (0 for the first):
    the share of the earlier image's corners (up to 300, on a 320x180 grey
    copy) that optical flow can't follow into it as one camera motion, i.e. a
    similarity transform RANSAC fits within 2 px. In a pan or a zoom most
    corners still move with the camera; across a cut almost none do, even
    between two shots of one stadium, whose colours match. An earlier image
    with under 10 corners (a black frame) can't show a cut, so it scores 0; a
    cut into such an image is still found, from the corners of the one before.

    Known false cut: an LED board switching on or off across the picture (all
    3 false cuts in the eval clips). At the coarsest pyramid level it sits in
    nearly every corner's window: a white strip over 13% of a real frame's
    height broke 0.97 (#33).
    ORB and SIFT matching kept that local but separated real cuts from pans
    less than half as well, and a false cut only splits a track, while a
    missed one joins two players."""
    import cv2

    def broken(a, b) -> float:
        corners = cv2.goodFeaturesToTrack(a, 300, 0.01, 7)
        if corners is None or len(corners) < 10:
            return 0.0  # nothing to follow, so no sign of a cut
        moved, found, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, None)
        ok = found.ravel() == 1
        if ok.sum() < 3:
            return 1.0
        _, inliers = cv2.estimateAffinePartial2D(
            corners[ok], moved[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        return 1.0 - (0 if inliers is None else int(inliers.sum())) / len(corners)

    before = None
    for img in images:
        grey = cv2.cvtColor(cv2.resize(img, (320, 180)), cv2.COLOR_BGR2GRAY)
        yield 0.0 if before is None else broken(before, grey)
        before = grey


def camera_cuts(breaks: Iterable[float]) -> list[int]:
    """Frame numbers (from 1) that start a new shot: those whose motion break
    (motion_breaks()) is over CUT_BREAK."""
    return [f for f, b in enumerate(breaks, start=1) if b > CUT_BREAK]


def football_cuts(clip_dir: Path) -> dict[int, list[Pred]]:
    """Tuned ByteTrack, started afresh at each camera cut (#33): the worker's
    settings and cut rule, but cuts found in the clip's JPEGs, where the
    worker decodes the uploaded video."""
    frames = football(clip_dir, imgsz=1280)
    images = map(clip_images(clip_dir), range(1, max(frames) + 1))
    return track(frames, cuts=camera_cuts(motion_breaks(images)), **TUNED_TRACKER)


STAGES: dict[str, Stage] = {
    "oracle": oracle,
    "coco640": partial(coco, imgsz=640),
    "coco1280": partial(coco, imgsz=1280),
    "football1280": partial(football, imgsz=1280),
    "football1280-oneball": partial(football, imgsz=1280, one_ball=True),
    "football1280-bytetrack": lambda clip_dir: track(football(clip_dir, imgsz=1280)),
    "football1280-bytetrack-tuned": lambda clip_dir: track(
        football(clip_dir, imgsz=1280), **TUNED_TRACKER
    ),
    "football1280-botsort-tuned": lambda clip_dir: track(
        football(clip_dir, imgsz=1280),
        clip_images(clip_dir),
        tracker="botsort",
        **TUNED_TRACKER,
    ),
    "football1280-bytetrack-cuts": football_cuts,
}

# Detection doesn't change between tracking trials and takes ~2 min a clip, so
# each process runs it once per clip and every trial only re-tracks (#31).
_football1280 = cache(partial(football, imgsz=1280))

# Stage functions whose keyword settings `python -m ml.eval.tune` may vary.
TUNABLE: dict[str, Callable[..., dict[int, list[Pred]]]] = {
    "coco": coco,
    "football": football,
    "bytetrack": lambda clip_dir, **settings: track(_football1280(clip_dir), **settings),
    "botsort": lambda clip_dir, **settings: track(
        _football1280(clip_dir), clip_images(clip_dir), tracker="botsort", **settings
    ),
}
