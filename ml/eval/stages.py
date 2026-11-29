"""Pipeline stages the eval harness can score.

A stage takes an eval clip's folder and returns its predictions for each frame.
#25 (COCO YOLO) and #30 (ByteTrack) add their stages to STAGES.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from ml.eval.data import CACHE
from ml.eval.ground_truth import load_clip

COCO_IDS = {0: "person", 32: "ball"}  # COCO's "person" and "sports ball"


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


def coco(clip_dir: Path, imgsz: int) -> dict[int, list[Pred]]:
    """Pretrained COCO yolo26m: it finds people and balls but knows no football
    roles. conf=0.001 keeps almost every box, so mAP sees the whole
    precision-recall curve rather than only the confident detections."""
    import torch
    from ultralytics import YOLO  # heavy, and only this stage needs it

    weights = CACHE.parent / "models" / "yolo26m.pt"  # downloaded on first use
    weights.parent.mkdir(parents=True, exist_ok=True)
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else 0
        if torch.cuda.is_available()
        else "cpu"
    )
    results = YOLO(weights).predict(
        clip_dir / "img1",
        stream=True,
        conf=0.001,
        classes=list(COCO_IDS),
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    return {int(Path(r.path).stem): coco_preds(r.boxes) for r in results}


def coco_preds(boxes) -> list[Pred]:
    """Ultralytics boxes (corner coordinates, COCO class ids) to Preds."""
    return [
        Pred(COCO_IDS[int(c)], s, x1, y1, x2 - x1, y2 - y1)
        for (x1, y1, x2, y2), s, c in zip(
            boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
        )
    ]


STAGES: dict[str, Stage] = {
    "oracle": oracle,
    "coco640": partial(coco, imgsz=640),
    "coco1280": partial(coco, imgsz=1280),
}
