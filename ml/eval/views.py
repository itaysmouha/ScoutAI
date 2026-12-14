"""How often the main-camera check (#80) throws away main-camera frames.

Every frame of the SoccerNet GSR clips is the main camera's wide view (checked
by eye in #80; their has_labeled_camera flag only marks frames without a
calibration label), so every frame main_camera() rejects is a mistake. The
clips have no replays, close-ups or crowd shots, so they can't show what the
check catches, only what it wrongly drops. It reuses the saved football1280
predictions for the people's sizes, so run once first:

    python -m ml.eval football1280 --split eval --save-preds
    python -m ml.eval.views --split eval

It prints each clip's rejected frames, before and after the vote per shot,
logs the totals to MLflow, and saves a contact sheet of up to 24 rejected
frames in .cache/views/ to check by eye.
"""

import argparse
from itertools import tee

import mlflow

from ml.eval import preds as saved
from ml.eval.__main__ import MLRUNS
from ml.eval.data import CACHE, SPLITS, ensure_eval_set
from ml.eval.stages import (
    MAX_PERSON,
    MIN_GRASS,
    camera_cuts,
    clip_images,
    grass_share,
    main_camera,
    motion_breaks,
    person_heights,
)

PERSON_CONF = 0.2  # the worker's COUNT_CONF: people counted from this score
SHEET = 24  # rejected frames on the contact sheet


def contact_sheet(tiles: list, path) -> None:
    """Save BGR images, labelled, as a 4-wide grid of 480x270 tiles."""
    import cv2
    import numpy as np

    small = []
    for label, img in tiles:
        t = cv2.resize(img, (480, 270))
        cv2.putText(t, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        small.append(t)
    small += [np.zeros_like(small[0])] * (-len(small) % 4)
    cv2.imwrite(str(path), np.vstack([np.hstack(small[i : i + 4]) for i in range(0, len(small), 4)]))


def main() -> None:
    a = argparse.ArgumentParser(prog="python -m ml.eval.views")
    a.add_argument("--split", choices=SPLITS, default="eval")
    args = a.parse_args()

    clips = {c.name: c for c in ensure_eval_set(args.split)}
    git_sha, preds = saved.load(args.split, "football1280")
    print(
        f"main_camera() on the {args.split} clips (all main camera): grass from {MIN_GRASS}, "
        f"people up to {MAX_PERSON} of the frame height; football1280 predictions from {git_sha}\n"
    )
    print("| clip | frames | fail per frame | rejected after the vote | shots |\n|---|---|---|---|---|")
    total = failed = rejected = 0
    tiles = []
    for name, c in clips.items():
        read = clip_images(c)
        n = max(preds[name])
        first = read(1)
        breaks, colours = tee(map(read, range(1, n + 1)))
        grass = list(grass_share(colours))
        cuts = camera_cuts(motion_breaks(breaks))
        people = person_heights(
            ((f, p.h) for f, ps in preds[name].items() for p in ps if p.cls != "ball" and p.score >= PERSON_CONF),
            n,
            first.shape[0],
        )
        kept = main_camera(grass, people, cuts)
        fails = main_camera(grass, people, range(2, n + 1)).count(False)  # every frame its own shot
        out = [f for f, k in enumerate(kept, start=1) if not k]
        tiles += [(f"{name} {f} g{grass[f - 1]:.2f} p{people[f - 1]:.2f}", read(f)) for f in out]
        total, failed, rejected = total + n, failed + fails, rejected + len(out)
        print(f"| {name} | {n} | {fails} | {len(out)} | {len(cuts) + 1} |")
    rate = rejected / total
    print(f"| all | {total} | {failed} | {rejected} ({rate:.2%}) | |")

    if tiles:
        sheet = CACHE.parent / "views" / f"{args.split}-rejected.jpg"
        sheet.parent.mkdir(exist_ok=True)
        contact_sheet(tiles[:: max(1, len(tiles) // SHEET)][:SHEET], sheet)
        print(f"\nrejected frames: {sheet}")

    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLRUNS / 'mlflow.db'}")
    mlflow.set_experiment("eval")
    with mlflow.start_run(run_name="main-camera"):
        mlflow.log_params(
            {"split": args.split, "min_grass": MIN_GRASS, "max_person": MAX_PERSON, "preds_sha": git_sha}
        )
        mlflow.log_metrics({"view/false_rejection": rate, "view/frame_fail": failed / total})


if __name__ == "__main__":
    main()
