"""Dump a stage's worst frames per error type, for error analysis.

    python -m ml.eval football1280 --save-preds     # once, keeps the predictions
    python -m ml.eval.errors football1280           # writes .cache/errors/eval/football1280/

Predictions are matched to ground truth per frame. People at or above --conf
match by IoU >= 0.5 (players/goalkeepers/referees pooled as "person", like
det/AP/person). Balls ignore --conf: each frame's top-scoring ball counts at any
score, as det/ball_coverage and det/ball_precision score it, so missed_ball and
false_ball are the frames those metrics count wrong. A ball track shows one ball
or none, so for it that's every ball; other stages' lower balls are left out, as
coverage leaves them out. A fixed cutoff hid real balls: at 0.3 the dump called
1,969 football1280-balltrack balls missed where coverage misses 1,125 (#101).
Balls match by centre distance (within the true box's longer side), since a
~14 px ball rarely reaches IoU 0.5. Error types:
missed_ball, false_ball, missed_person, false_person, and role_swap (a matched
person box with the wrong role). The worst frames of each type are drawn with
the errors in red, other ground truth in green and other predictions in yellow.
Ball errors are drawn as zoomed crops, because the ball is only ~12 px wide.
Unlabelled people (coaches, subs, ball boys) show up as false_person.
"""

import argparse
import json
from collections import Counter, defaultdict

from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from ml.eval import preds as saved
from ml.eval.data import CACHE, SPLITS
from ml.eval.ground_truth import load_clip
from ml.eval.metrics import PERSON_OR_BALL, ROLES, iou, match_balls
from ml.eval.stages import Pred, top_ball

CATEGORIES = ["missed_ball", "false_ball", "missed_person", "false_person", "role_swap"]
FONT = ImageFont.load_default(
    size=24
)  # drawn on the full 1920 px frame, before resizing


def frame_errors(gt: list, preds: list, conf: float) -> dict[str, list]:
    """Error type -> the boxes at fault (ground truth for misses, predictions otherwise)."""
    out = defaultdict(list)
    g = [b for b in gt if PERSON_OR_BALL[b.cls] == "person"]
    p = [b for b in preds if PERSON_OR_BALL[b.cls] == "person" and b.score >= conf]
    ious = iou(g, p)
    rows, cols = linear_sum_assignment(-ious) if ious.size else ([], [])
    matched = [(r, c) for r, c in zip(rows, cols) if ious[r, c] >= 0.5]
    hit_g, hit_p = {r for r, _ in matched}, {c for _, c in matched}
    out["missed_person"] += [b for i, b in enumerate(g) if i not in hit_g]
    out["false_person"] += [b for i, b in enumerate(p) if i not in hit_p]
    out["role_swap"] += [
        (g[r], p[c]) for r, c in matched if p[c].cls in ROLES and p[c].cls != g[r].cls
    ]
    pairs = match_balls(
        [b for b in gt if b.cls == "ball"],
        [b for b in top_ball(preds) if b.cls == "ball"],
    )
    found = {id(b) for _, b in pairs if b is not None}
    out["missed_ball"] += [b for b in gt if b.cls == "ball" and id(b) not in found]
    out["false_ball"] += [p for p, b in pairs if b is None]
    return out


def draw(img: Image.Image, gt: list, preds: list, bad: list, conf: float) -> None:
    d = ImageDraw.Draw(img)
    bad_ids = {
        id(b) for pair in bad for b in (pair if isinstance(pair, tuple) else (pair,))
    }
    for b in gt:
        if id(b) not in bad_ids:
            d.rectangle([b.x, b.y, b.x + b.w, b.y + b.h], outline=(0, 200, 0), width=2)
    for p in preds:
        if p.score >= conf and id(p) not in bad_ids:
            d.rectangle(
                [p.x, p.y, p.x + p.w, p.y + p.h], outline=(255, 220, 0), width=1
            )
    for item in bad:
        g, p = item if isinstance(item, tuple) else (None, item)
        d.rectangle([p.x, p.y, p.x + p.w, p.y + p.h], outline=(255, 0, 0), width=4)
        if g:
            label = f"{g.cls}->{p.cls} {p.score:.2f}"
        elif isinstance(p, Pred):
            label = f"{p.cls} {p.score:.2f}"
        else:
            label = f"missed {p.cls}"
        d.text((p.x, max(0, p.y - 26)), label, fill=(255, 0, 0), font=FONT)


def main() -> None:
    a = argparse.ArgumentParser(prog="python -m ml.eval.errors")
    a.add_argument("stage")
    a.add_argument("--split", choices=SPLITS, default="eval")
    a.add_argument(
        "--conf",
        type=float,
        default=0.3,
        help="ignore person predictions below this score",
    )
    a.add_argument("--top", type=int, default=8, help="frames to draw per error type")
    args = a.parse_args()

    git_sha, preds = saved.load(args.split, args.stage)
    out = CACHE.parent / "errors" / args.split / args.stage
    clip_dirs = {c: CACHE.parent / args.split / c for c in preds}
    counts = {c: Counter() for c in CATEGORIES}
    per_clip = defaultdict(Counter)
    confusion = Counter()
    worst = {c: [] for c in CATEGORIES}  # (count, clip, frame, errors)
    gts = {}
    for clip, frames in preds.items():
        gts[clip] = gt = load_clip(clip_dirs[clip])
        for frame, boxes in gt.items():
            errs = frame_errors(boxes, frames.get(frame, []), args.conf)
            for cat in CATEGORIES:
                n = len(errs[cat])
                counts[cat]["total"] += n
                per_clip[clip][cat] += n
                if n:
                    worst[cat].append((n, clip, frame, errs[cat]))
            for g, p in errs["role_swap"]:
                confusion[f"{g.cls}->{p.cls}"] += 1

    for cat in CATEGORIES:
        (out / cat).mkdir(parents=True, exist_ok=True)
        for old in (out / cat).glob("*.jpg"):
            old.unlink()
        # The worst frames, at most half from any one clip and at least 1 s (25 frames)
        # apart, so near-identical neighbours and one clip can't fill the set.
        picked, per = [], Counter()
        for item in sorted(worst[cat], key=lambda w: -w[0]):
            if len(picked) == args.top:
                break
            near = any(c == item[1] and abs(f - item[2]) < 25 for _, c, f, _ in picked)
            if per[item[1]] < max(1, args.top // 2) and not near:
                picked.append(item)
                per[item[1]] += 1
        for n, clip, frame, bad in picked:
            img = Image.open(clip_dirs[clip] / "img1" / f"{frame:06d}.jpg").convert(
                "RGB"
            )
            draw(img, gts[clip][frame], preds[clip].get(frame, []), bad, args.conf)
            if cat.endswith("ball"):
                p = bad[0]
                cx, cy = p.x + p.w / 2, p.y + p.h / 2
                img = img.crop((cx - 160, cy - 160, cx + 160, cy + 160)).resize(
                    (640, 640)
                )
            else:
                img = img.resize((1280, round(img.height * 1280 / img.width)))
            img.save(out / cat / f"{clip}_{frame:06d}_{n}.jpg", quality=85)

    summary = {
        "stage": args.stage,
        "split": args.split,
        "preds_from": git_sha,
        "conf": args.conf,
        "frames": sum(len(g) for g in gts.values()),
        "totals": {c: counts[c]["total"] for c in CATEGORIES},
        "per_clip": {clip: dict(c) for clip, c in per_clip.items()},
        "role_confusion": dict(confusion.most_common()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"\nframes drawn under {out}")


if __name__ == "__main__":
    main()
