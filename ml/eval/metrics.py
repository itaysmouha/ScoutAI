"""Score a stage's predictions against the eval set's ground truth.

Every metric pools all clips (rather than averaging per clip), because some
clips lack a class entirely: SNGS-138 has no goalkeepers.
"""

import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.optimize import linear_sum_assignment
from trackeval.metrics import HOTA, Identity

from ml.eval.ground_truth import Box
from ml.eval.stages import Pred

CLASSES = ["player", "goalkeeper", "referee", "ball"]
FLIP = {"left": "right", "right": "left"}

Clips = dict[str, dict[int, list]]  # clip name -> frame -> boxes


def evaluate(gt: Clips, preds: Clips) -> dict[str, float]:
    """Detection always; tracking and team only if the stage outputs those fields."""
    every = [p for frames in preds.values() for ps in frames.values() for p in ps]
    metrics = detection(gt, preds)
    if any(p.track_id is not None for p in every):
        metrics |= tracking(gt, preds)
    if any(p.team is not None for p in every):
        metrics |= team(gt, preds)
    return metrics


def iou(a: list[Box | Pred], b: list[Box | Pred]) -> np.ndarray:
    """IoU matrix of shape (len(a), len(b))."""
    a = np.array([[o.x, o.y, o.w, o.h] for o in a], dtype=float).reshape(-1, 4)
    b = np.array([[o.x, o.y, o.w, o.h] for o in b], dtype=float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(
        a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:]
    )
    inter = np.clip(bottom_right - top_left, 0, None).prod(-1)
    union = a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def detection(gt: Clips, preds: Clips) -> dict[str, float]:
    """COCO AP (IoU .5:.95) and AP50 per class, and their mean over classes."""
    images, anns, dets = [], [], []
    for clip, frames in gt.items():
        for frame, boxes in frames.items():
            image_id = len(images) + 1
            images.append({"id": image_id})
            for b in boxes:
                anns.append(
                    {
                        "id": len(anns) + 1,
                        "image_id": image_id,
                        "category_id": CLASSES.index(b.cls) + 1,
                        "bbox": [b.x, b.y, b.w, b.h],
                        "area": b.w * b.h,
                        "iscrowd": 0,
                    }
                )
            for p in preds[clip].get(frame, []):
                dets.append(
                    {
                        "image_id": image_id,
                        "category_id": CLASSES.index(p.cls) + 1,
                        "bbox": [p.x, p.y, p.w, p.h],
                        "score": p.score,
                    }
                )

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints progress
        coco_gt = COCO()
        coco_gt.dataset = {
            "images": images,
            "annotations": anns,
            "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)],
        }
        coco_gt.createIndex()
        ev = COCOeval(coco_gt, coco_gt.loadRes(dets), "bbox")
        ev.evaluate()
        ev.accumulate()

    # precision: [IoU threshold, recall level, class, area range, max dets];
    # take area "all" and 100 dets. A class with no ground truth stays at -1.
    precision = ev.eval["precision"][:, :, :, 0, -1]
    metrics = {}
    for k, cls in enumerate(CLASSES):
        p = precision[:, :, k]
        if (p > -1).any():
            metrics[f"det/AP/{cls}"] = float(p.mean())
            metrics[f"det/AP50/{cls}"] = float(p[0].mean())
    present = [c for c in CLASSES if f"det/AP/{c}" in metrics]
    metrics["det/mAP"] = float(np.mean([metrics[f"det/AP/{c}"] for c in present]))
    metrics["det/AP50"] = float(np.mean([metrics[f"det/AP50/{c}"] for c in present]))
    return metrics


def tracking(gt: Clips, preds: Clips) -> dict[str, float]:
    """Class-agnostic HOTA (with DetA and AssA) and IDF1, via SoccerNet's TrackEval."""
    hota, identity = HOTA(), Identity({"PRINT_CONFIG": False})
    hota_res, identity_res = {}, {}
    for clip in gt:
        data = _trackeval_data(gt[clip], preds[clip])
        hota_res[clip] = hota.eval_sequence(data)
        identity_res[clip] = identity.eval_sequence(data)
    h = hota.combine_sequences(hota_res)
    i = identity.combine_sequences(identity_res)
    return {
        "track/HOTA": float(np.mean(h["HOTA"])),  # mean over IoU thresholds .05:.95
        "track/DetA": float(np.mean(h["DetA"])),
        "track/AssA": float(np.mean(h["AssA"])),
        "track/IDF1": float(i["IDF1"]),
    }


def _trackeval_data(
    gt_frames: dict[int, list[Box]], pred_frames: dict[int, list[Pred]]
) -> dict:
    """One clip in TrackEval's per-sequence format, with IDs renumbered from 0."""
    gt_ids = _renumber(b.track_id for bs in gt_frames.values() for b in bs)
    pred_ids = _renumber(p.track_id for ps in pred_frames.values() for p in ps)
    gt_seq, pred_seq, sims = [], [], []
    for frame in sorted(gt_frames):
        g = gt_frames[frame]
        p = [p for p in pred_frames.get(frame, []) if p.track_id is not None]
        gt_seq.append(np.array([gt_ids[b.track_id] for b in g], dtype=int))
        pred_seq.append(np.array([pred_ids[q.track_id] for q in p], dtype=int))
        sims.append(iou(g, p))
    return {
        "num_timesteps": len(gt_seq),
        "num_gt_ids": len(gt_ids),
        "num_tracker_ids": len(pred_ids),
        "num_gt_dets": sum(map(len, gt_seq)),
        "num_tracker_dets": sum(map(len, pred_seq)),
        "gt_ids": gt_seq,
        "tracker_ids": pred_seq,
        "similarity_scores": sims,
    }


def _renumber(ids) -> dict[int, int]:
    return {tid: n for n, tid in enumerate(sorted({i for i in ids if i is not None}))}


def team(gt: Clips, preds: Clips) -> dict[str, float]:
    """Share of team-labelled ground-truth boxes, matched at IoU >= 0.5, whose
    predicted team is right. A clustering stage can't know which team is "left",
    so each clip is scored with whichever of the two labellings fits better."""
    correct = total = 0
    for clip, frames in gt.items():
        same = flipped = 0
        for frame, g in frames.items():
            p = preds[clip].get(frame, [])
            ious = iou(g, p)
            for r, c in zip(*linear_sum_assignment(ious, maximize=True)):
                if ious[r, c] >= 0.5 and g[r].team:
                    total += 1
                    same += p[c].team == g[r].team
                    flipped += p[c].team == FLIP[g[r].team]
        correct += max(same, flipped)
    return {"team/accuracy": correct / total}


def format_report(
    stage: str, clips: list[str], git_sha: str, metrics: dict[str, float]
) -> str:
    rows = "\n".join(f"| `{k}` | {v:.3f} |" for k, v in metrics.items())
    return (
        f"# Eval report: `{stage}`\n\n"
        f"Clips ({len(clips)}): {', '.join(clips)}  \n"
        f"Commit: `{git_sha}`\n\n"
        f"| Metric | Value |\n|---|---|\n{rows}\n"
    )
