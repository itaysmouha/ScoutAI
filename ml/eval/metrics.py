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

ROLES = ["player", "goalkeeper", "referee"]
PERSON_OR_BALL = dict.fromkeys([*ROLES, "person"], "person") | {"ball": "ball"}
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
    """COCO AP (IoU .5:.95) and AP50.

    Players, goalkeepers and referees are always scored together as "person" as
    well, so a COCO model (which knows no football roles) and a fine-tuned one
    compare on the same numbers: det/mAP and det/AP50 average person and ball.
    AP per role is added only for stages that output roles.
    """
    coarse = _coco_ap(gt, preds, ["person", "ball"], PERSON_OR_BALL.get)
    metrics = coarse | {
        "det/mAP": float(
            np.mean([v for k, v in coarse.items() if k.startswith("det/AP/")])
        ),
        "det/AP50": float(
            np.mean([v for k, v in coarse.items() if k.startswith("det/AP50/")])
        ),
    }
    if any(
        p.cls in ROLES
        for frames in preds.values()
        for ps in frames.values()
        for p in ps
    ):
        metrics |= _coco_ap(gt, preds, ROLES, lambda cls: cls)
    return metrics | ball(gt, preds)


def ball(gt: Clips, preds: Clips) -> dict[str, float]:
    """Ball recall at the best score threshold that keeps precision >= 0.85.

    The ball is ~14 px wide, so a box a few pixels off already fails IoU 0.5 and
    AP calls it a miss. Here a prediction finds a ball if its centre lies within
    the true box's longer side of the true centre. As in COCO, predictions claim
    balls in score order, each ball once. Fixing the precision stops a stage from
    raising recall just by keeping more low-score boxes.
    """
    hits, n_gt = [], 0  # (score, found a ball) for every ball prediction
    for clip, frames in gt.items():
        for frame, boxes in frames.items():
            true = [b for b in boxes if b.cls == "ball"]
            n_gt += len(true)
            balls = [p for p in preds[clip].get(frame, []) if p.cls == "ball"]
            hits += [(p.score, b is not None) for p, b in match_balls(true, balls)]
    hits.sort(key=lambda h: -h[0])
    found = np.cumsum([hit for _, hit in hits])
    ok = found / np.arange(1, len(hits) + 1) >= 0.85
    recall = found[ok].max() / n_gt if n_gt and ok.any() else 0.0
    return {"det/ball_recall_p85": float(recall)} | continuity(gt, preds)


def match_balls(true: list[Box], preds: list[Pred]) -> list[tuple[Pred, Box | None]]:
    """Each ball prediction, in score order, with the true ball it finds or None.
    A prediction finds the nearest unclaimed ball whose centre is within that
    ball's longer side of its own centre."""
    free, out = list(true), []
    for p in sorted(preds, key=lambda p: -p.score):
        near = [b for b in free if _distance(b, p) <= max(b.w, b.h)]
        b = min(near, key=lambda b: _distance(b, p), default=None)
        if b is not None:
            free.remove(b)
        out.append((p, b))
    return out


def continuity(gt: Clips, preds: Clips) -> dict[str, float]:
    """How well each frame's top-scoring ball follows the real one (#34), at
    any score, since a ball track shows one ball or none:
    coverage: share of frames with a labelled ball where it's found;
    precision: share of frames showing a ball where it's the ball;
    continuity: chance a found ball is found again in the next frame, if one
    is labelled there (1 - breaks / found; a run lasts 1 / (1 - c) frames)."""
    labelled = shown = found = breaks = 0
    for clip, frames in gt.items():
        before = False  # the ball was found in the frame before
        for frame in sorted(frames):
            true = next((b for b in frames[frame] if b.cls == "ball"), None)
            balls = [p for p in preds[clip].get(frame, []) if p.cls == "ball"]
            top = max(balls, key=lambda p: p.score, default=None)
            hit = bool(true and top and _distance(true, top) <= max(true.w, true.h))
            labelled += true is not None
            shown += top is not None
            found += hit
            breaks += before and true is not None and not hit
            before = hit
    return {
        "det/ball_coverage": found / labelled if labelled else 0.0,
        "det/ball_precision": found / shown if shown else 0.0,
        "det/ball_continuity": 1 - breaks / found if found else 0.0,
    }


def _distance(a: Box | Pred, b: Box | Pred) -> float:
    return float(np.hypot(a.x + a.w / 2 - b.x - b.w / 2, a.y + a.h / 2 - b.y - b.h / 2))


def _coco_ap(gt: Clips, preds: Clips, classes: list[str], label) -> dict[str, float]:
    """AP and AP50 for each of `classes` that has ground truth. `label` maps a box's
    class to the class it's scored as; boxes it maps outside `classes` are left out."""
    images, anns, dets = [], [], []
    for clip, frames in gt.items():
        for frame, boxes in frames.items():
            image_id = len(images) + 1
            images.append({"id": image_id})
            for b in boxes:
                if (cls := label(b.cls)) in classes:
                    anns.append(
                        {
                            "id": len(anns) + 1,
                            "image_id": image_id,
                            "category_id": classes.index(cls) + 1,
                            "bbox": [b.x, b.y, b.w, b.h],
                            "area": b.w * b.h,
                            "iscrowd": 0,
                        }
                    )
            for p in preds[clip].get(frame, []):
                if (cls := label(p.cls)) in classes:
                    dets.append(
                        {
                            "image_id": image_id,
                            "category_id": classes.index(cls) + 1,
                            "bbox": [p.x, p.y, p.w, p.h],
                            "score": p.score,
                        }
                    )

    if (
        not dets
    ):  # pycocotools' loadRes fails on an empty list; finding nothing scores 0
        present = sorted({a["category_id"] for a in anns})
        return {
            f"det/{m}/{classes[k - 1]}": 0.0 for k in present for m in ("AP", "AP50")
        }

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints progress
        coco_gt = COCO()
        coco_gt.dataset = {
            "images": images,
            "annotations": anns,
            "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)],
        }
        coco_gt.createIndex()
        ev = COCOeval(coco_gt, coco_gt.loadRes(dets), "bbox")
        ev.evaluate()
        ev.accumulate()

    # precision: [IoU threshold, recall level, class, area range, max dets];
    # take area "all" and 100 dets. A class with no ground truth stays at -1.
    precision = ev.eval["precision"][:, :, :, 0, -1]
    metrics = {}
    for k, cls in enumerate(classes):
        p = precision[:, :, k]
        if (p > -1).any():
            metrics[f"det/AP/{cls}"] = float(p.mean())
            metrics[f"det/AP50/{cls}"] = float(p[0].mean())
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
