"""Pipeline stages the eval harness can score.

A stage takes an eval clip's folder and returns its predictions for each frame.
#25 (COCO YOLO) and #30 (ByteTrack) add their stages to STAGES.
"""

import hashlib
import math
import os
import statistics
from collections.abc import Callable, Iterable, Iterator, Sequence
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
# ball_track() settings tuned on the tune split (#34), 100 Optuna trials for
# ball recall at 85% precision: 0.574 (top_ball) -> 0.621 there. The gate is
# wide, 112 px a frame, since a kicked ball and a panning camera move it fast.
# A ball from 0.067 extends the track and one from 0.056 starts it; one from
# 0.48 anywhere takes it over, which undoes lock-on to a false ball. Gaps up
# to 6 frames (0.24 s at 25 fps) are filled.
BALL_TRACK = {"gate": 112.0, "low": 0.067, "restart": 0.056, "max_gap": 6, "switch": 0.48}
# main_camera() thresholds (#80), from the tune split, where every frame is
# the main camera: grass_share() was 0.34 at the lowest (1st percentile 0.39)
# and the median person box at most 0.137 of the frame height (people from
# score 0.2). Each limit leaves about a 2x margin; a close-up player fills
# roughly half the frame height or more, and a crowd shot has almost no grass.
MIN_GRASS = 0.2
MAX_PERSON = 0.3
# Pitch green in OpenCV HSV: hue 30-90 of 0-180 (yellow-green to cyan-green),
# with saturation and brightness from 50 and 40, so grey stands, white lines
# and dark shadows don't count.
GRASS_HSV = ((30, 50, 40), (90, 255, 255))
# shirt_colour() reads the shirt from this part of a person box, as shares of
# its width (left, right) and height (top, bottom): the middle half across,
# from below the head to above the shorts.
TORSO = (0.25, 0.75, 0.15, 0.5)
PEOPLE = ("player", "goalkeeper", "referee")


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


def ball_track(
    frames: dict[int, list[Pred]],
    cuts: Iterable[int] = (),
    *,
    gate: float,
    low: float,
    restart: float,
    max_gap: int,
    switch: float,
) -> dict[int, list[Pred]]:
    """Follow the one ball through the clip (#34) instead of trusting each
    frame's top score: about 12% of frames have a false ball (a head, a sock,
    a line mark) outscoring the real one, which is still a candidate.

    Once the ball is found, each frame takes its best ball from low up whose
    centre is within gate px per elapsed frame of the last ball; balls further
    off are outliers and dropped. A frame with none stays empty, and a gap of
    up to max_gap frames is filled by interpolating between the two balls
    around it, at the lower of their scores. After a longer gap, at a camera
    cut (#33), and at the start, the track has to be found again: the best
    ball from restart up. A ball from switch up anywhere also takes over,
    unless one that strong is in the gate, without filling the gap: once the
    track latches onto a false ball, the gate would otherwise drop even a
    confident real one (288 eval frames in the first tuned run, #34). Every
    other box is kept as it is. Frames are numbered from 1, as in track()."""
    out = {
        f: [p for p in frames.get(f, []) if p.cls != "ball"]
        for f in range(1, max(frames, default=0) + 1)
    }
    cuts, last, at = set(cuts), None, 0
    for f in out:
        if f in cuts or f - at - 1 > max_gap:
            last = None
        candidates = sorted(
            (p for p in frames.get(f, []) if p.cls == "ball"), key=lambda p: -p.score
        )
        jump = False
        if last is None:
            ok = [p for p in candidates if p.score >= restart]
        else:
            ok = [
                p
                for p in candidates
                if p.score >= low and _centre_distance(last, p) <= gate * (f - at)
            ]
            strong = candidates and candidates[0].score >= switch
            if strong and not (ok and ok[0].score >= switch):
                ok, jump = candidates[:1], True
        if not ok:
            continue
        pick = ok[0]
        if last is not None and not jump:
            for g in range(at + 1, f):
                k = (g - at) / (f - at)
                out[g].append(
                    replace(
                        last,
                        score=min(last.score, pick.score),
                        **{
                            a: getattr(last, a) + (getattr(pick, a) - getattr(last, a)) * k
                            for a in "xywh"
                        },
                    )
                )
        out[f].append(pick)
        last, at = pick, f
    return out


def _centre_distance(a: Pred, b: Pred) -> float:
    return math.hypot(a.x + a.w / 2 - b.x - b.w / 2, a.y + a.h / 2 - b.y - b.h / 2)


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


def grass_share(images: Iterable) -> Iterator[float]:
    """The share of each BGR image that is pitch green (GRASS_HSV)."""
    import cv2

    for img in images:
        hsv = cv2.cvtColor(cv2.resize(img, (320, 180)), cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, *GRASS_HSV)
        yield cv2.countNonZero(green) / green.size


def person_heights(
    boxes: Iterable[tuple[int, float]], frames: int, frame_height: float
) -> list[float]:
    """For frames 1..frames, the median height of the frame's person boxes
    (frame number, height in px) as a share of the frame height: 0.0 where
    there are none."""
    by_frame: dict[int, list[float]] = {}
    for f, h in boxes:
        by_frame.setdefault(f, []).append(h)
    return [
        statistics.median(by_frame[f]) / frame_height if f in by_frame else 0.0
        for f in range(1, frames + 1)
    ]


def main_camera(
    grass: Sequence[float], people: Sequence[float], cuts: Iterable[int]
) -> list[bool]:
    """Whether each frame (grass_share(), person_heights()) is the main
    camera's wide view of play, which the metrics come from (#80). A frame
    passes with grass from MIN_GRASS and people no taller than MAX_PERSON (a
    close-up of a player on grass is still green); then each shot, from one
    cut (#33) to the next, is kept or dropped whole by majority, a tie kept,
    so one odd frame doesn't cut a hole in a shot."""
    ok = [g >= MIN_GRASS and p <= MAX_PERSON for g, p in zip(grass, people, strict=True)]
    starts = sorted({1, len(ok) + 1, *(c for c in cuts if c <= len(ok))})
    out: list[bool] = []
    for a, b in zip(starts, starts[1:]):
        shot = ok[a - 1 : b - 1]
        out += [2 * sum(shot) >= len(shot)] * len(shot)
    return out


def shirt_colour(img, p: Pred):
    """The shirt's colour without its lightness: the median Lab a and b of the
    box's torso (TORSO) in the BGR image, leaving out pitch green (GRASS_HSV)
    that shows past the body. Lab, because distance there follows how
    different two colours look, which KMeans relies on. Lightness is dropped
    because sun and shade change it more than kits differ: on the tune split,
    where two clips are half in shade, it lifted team accuracy from 0.819 to
    0.925, though clips in even light lost up to 0.04 (#35). The median, because
    it ignores the numbers, stripes and arms that a mean would blend in. A
    torso that is all green (a green kit) keeps every pixel."""
    import cv2
    import numpy as np

    left, right, top, bottom = TORSO
    crop = img[
        max(0, int(p.y + p.h * top)) : math.ceil(p.y + p.h * bottom),
        max(0, int(p.x + p.w * left)) : math.ceil(p.x + p.w * right),
    ]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    shirt = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), *GRASS_HSV).ravel() == 0
    return np.median((lab[shirt] if shirt.any() else lab)[:, 1:], axis=0)


def jersey_teams(
    frames: dict[int, list[Pred]], images: Callable
) -> dict[int, list[Pred]]:
    """Split the clip's players into two teams by shirt colour (#35): KMeans
    with k=2 over the shirt_colour() of every player box, so each team is the
    cluster of its kit's colour. Boxes the detector calls referees are
    clustered too, because in some games it calls a whole team referees (#26;
    on the tune split, 4,462 and 6,610 boxes in two clips, #35); real referees get
    a team as well, until #37 picks them out. Goalkeepers wear their own
    colours, so they stay out of the clustering and join the team with the
    nearest centre. The ball gets no team. Which team is "left" is arbitrary:
    the eval scores either labelling. images: frame number -> BGR image."""
    import cv2
    import numpy as np

    colours = {
        (f, i): shirt_colour(img, p)
        for f, ps in frames.items()
        if any(p.cls in PEOPLE for p in ps)
        for img in [images(f)]
        for i, p in enumerate(ps)
        if p.cls in PEOPLE
    }
    players = np.float32(
        [c for (f, i), c in colours.items() if frames[f][i].cls != "goalkeeper"]
    )
    cv2.setRNGSeed(0)  # KMeans++ seeding is random; fix it so reruns agree
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    _, _, centres = cv2.kmeans(players, 2, None, stop, 5, cv2.KMEANS_PP_CENTERS)

    def side(colour) -> str:
        return ("left", "right")[int(np.linalg.norm(centres - colour, axis=1).argmin())]

    return {
        f: [
            replace(p, team=side(colours[f, i])) if (f, i) in colours else p
            for i, p in enumerate(ps)
        ]
        for f, ps in frames.items()
    }


def football_cuts(clip_dir: Path) -> dict[int, list[Pred]]:
    """Tuned ByteTrack, started afresh at each camera cut (#33): the worker's
    settings and cut rule, but cuts found in the clip's JPEGs, where the
    worker decodes the uploaded video."""
    frames = football(clip_dir, imgsz=1280)
    images = map(clip_images(clip_dir), range(1, max(frames) + 1))
    return track(frames, cuts=camera_cuts(motion_breaks(images)), **TUNED_TRACKER)


@cache
def clip_cuts(clip_dir: Path) -> list[int]:
    """The clip's camera cuts (#33), found in its JPEGs. Cached, so ball_track
    tuning trials don't re-read every image."""
    n = len(list((clip_dir / "img1").glob("*.jpg")))
    return camera_cuts(motion_breaks(map(clip_images(clip_dir), range(1, n + 1))))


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
    "football1280-jersey": lambda clip_dir: jersey_teams(
        football_cuts(clip_dir), clip_images(clip_dir)
    ),
    "football1280-balltrack": lambda clip_dir: ball_track(
        football(clip_dir, imgsz=1280), clip_cuts(clip_dir), **BALL_TRACK
    ),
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
    "balltrack": lambda clip_dir, **settings: ball_track(
        _football1280(clip_dir), clip_cuts(clip_dir), **settings
    ),
}
