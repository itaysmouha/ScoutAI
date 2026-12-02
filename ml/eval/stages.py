"""Pipeline stages the eval harness can score.

A stage takes an eval clip's folder and returns its predictions for each frame.
#25 (COCO YOLO) and #30 (ByteTrack) add their stages to STAGES.
"""

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from ml.eval.data import CACHE
from ml.eval.ground_truth import load_clip

COCO_IDS = {0: "person", 32: "ball"}  # COCO's "person" and "sports ball"
MODELS = CACHE.parent / "models"
# The #26 fine-tune's best.pt. Pinned, so a later training run can't silently
# change what football1280 scores.
FOOTBALL_WEIGHTS = "models/gsr-yolo26m-1280/20261130T033010Z/best.pt"
FOOTBALL_SHA256 = "a9bee0b933aa9b07e7cb52da1ea3dd75d346f16f02257300912d679498e4e90b"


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


STAGES: dict[str, Stage] = {
    "oracle": oracle,
    "coco640": partial(coco, imgsz=640),
    "coco1280": partial(coco, imgsz=1280),
    "football1280": partial(football, imgsz=1280),
    "football1280-oneball": partial(football, imgsz=1280, one_ball=True),
}

# Stage functions whose keyword settings `python -m ml.eval.tune` may vary.
TUNABLE: dict[str, Callable[..., dict[int, list[Pred]]]] = {
    "coco": coco,
    "football": football,
}
