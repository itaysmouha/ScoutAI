"""Check that tracking resets at camera cuts (#33), on spliced clips.

The eval clips are one shot each, so this makes cuts: for every ordered pair
of a split's clips, A's frames before frame `at` then B's frames from `at` on,
at 5 points. Each game gives two clips, so 1 in 5 splices joins two shots of
one match (same stadium, kits and light), the hardest kind to see. It reuses
the saved football1280 predictions, so run once first:

    python -m ml.eval football1280 --split eval --save-preds
    python -m ml.eval.cuts --split eval [--h264]

--h264 finds the cuts in an H.264 copy of each clip (made once with ffmpeg),
decoded by OpenCV as the worker decodes uploads, instead of in its JPEGs.

It reports the motion break (stages.motion_breaks) at the weakest splice of
each kind and the strongest anywhere in the real clips, which have no cuts:
the margin on each side of CUT_BREAK; and the splices camera_cuts() misses.
Then, for the splices at frame 376, tracking with #31's settings as the
worker does: the IDs seen on both sides of the splice and HOTA/IDF1, without
and with a reset at the cuts found, plus the real clips for reference. With
the reset, a found cut can't have an ID on both sides, so that zero rests on
the cuts being found.
"""

import argparse
import json
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import replace
from itertools import permutations
from pathlib import Path

from ml.eval import preds as saved
from ml.eval.data import SPLITS, ensure_eval_set
from ml.eval.ground_truth import load_clip
from ml.eval.metrics import evaluate
from ml.eval.stages import (
    CUT_BREAK,
    TUNED_TRACKER,
    camera_cuts,
    clip_images,
    motion_breaks,
    track,
)

POINTS = (151, 301, 376, 451, 601)  # first frame from the second clip
AT = 376  # the splice point that is tracked and scored
GT_OFFSET = 10_000  # keeps the second clip's labelled IDs apart from the first's


def splice(a: dict, b: dict, at: int = AT) -> dict:
    """Frame -> value: a's frames before at, then b's from at on."""
    return {f: v for f, v in a.items() if f < at} | {f: v for f, v in b.items() if f >= at}


def ids_across(tracked: dict, at: int = AT) -> int:
    """How many track IDs appear both before frame at and from it on."""
    before = {p.track_id for f, ps in tracked.items() if f < at for p in ps}
    after = {p.track_id for f, ps in tracked.items() if f >= at for p in ps}
    return len(before & after)


def clip_frames(clip: Path, frames: Iterable[int], h264: bool) -> Iterator:
    """The clip's BGR frames, in order: its JPEGs, or an H.264 copy (libx264
    crf 23, like a typical upload) decoded by OpenCV."""
    import cv2

    if not h264:
        yield from map(clip_images(clip), frames)
        return
    mp4 = clip.with_suffix(".h264.mp4")  # beside the clip folder, made once
    if not mp4.exists():
        tmp = mp4.with_suffix(".tmp.mp4")
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-framerate", "25",
             "-i", str(clip / "img1" / "%06d.jpg"), "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "23", "-pix_fmt", "yuv420p", str(tmp)],
            check=True,
        )
        tmp.rename(mp4)
    video = cv2.VideoCapture(str(mp4))
    while (got := video.read())[0]:
        yield got[1]


def keeping(frames: Iterable, wanted: set[int], kept: dict) -> Iterator:
    """Pass the frames on, keeping those numbered (from 1) in wanted in kept."""
    for f, img in enumerate(frames, start=1):
        if f in wanted:
            kept[f] = img
        yield img


def main() -> None:
    a = argparse.ArgumentParser(prog="python -m ml.eval.cuts")
    a.add_argument("--split", choices=SPLITS, default="eval")
    a.add_argument("--h264", action="store_true")
    args = a.parse_args()

    clips = {c.name: c for c in ensure_eval_set(args.split)}
    git_sha, preds = saved.load(args.split, "football1280")
    gt = {name: load_clip(c) for name, c in clips.items()}
    game = {
        name: json.loads((c / "Labels-GameState.json").read_text())["info"]["game_id"]
        for name, c in clips.items()
    }
    breaks, kept = {}, {}  # clip -> frame -> motion break; clip -> frame -> image
    for name, c in clips.items():
        kept[name] = {}
        # Frames 1..N by number, so a missing JPEG raises rather than shifting
        # every later frame's number.
        numbers = range(1, max(gt[name]) + 1)
        wanted = {p - 1 for p in POINTS} | set(POINTS)
        frames = keeping(clip_frames(c, numbers, args.h264), wanted, kept[name])
        breaks[name] = dict(enumerate(motion_breaks(frames), start=1))

    weakest = {"same game": [], "other games": []}  # (break at the splice, where)
    spliced_gt, plain, reset = {}, {}, {}
    for x, y in permutations(sorted(clips), 2):
        jumps = {at: list(motion_breaks([kept[x][at - 1], kept[y][at]]))[1] for at in POINTS}
        kind = "same game" if game[x] == game[y] else "other games"
        weakest[kind] += [(b, f"{x}+{y} at {at}") for at, b in jumps.items()]

        name = f"{x}+{y}"
        cuts = camera_cuts((splice(breaks[x], breaks[y]) | {AT: jumps[AT]}).values())
        relabelled = {
            f: [replace(b, track_id=b.track_id + GT_OFFSET) for b in bs]
            for f, bs in gt[y].items()
        }
        spliced_gt[name] = splice(gt[x], relabelled)
        boxes = splice(preds[x], preds[y])
        plain[name] = track(boxes, **TUNED_TRACKER)
        reset[name] = track(boxes, cuts=cuts, **TUNED_TRACKER)

    source = "H.264 copies" if args.h264 else "JPEGs"
    every = weakest["same game"] + weakest["other games"]
    missed = [where for b, where in every if b <= CUT_BREAK]
    real = [(b, f"{name} frame {f}") for name, bs in breaks.items() for f, b in bs.items()]
    real_cuts = {name: cuts for name, bs in breaks.items() if (cuts := camera_cuts(bs.values()))}
    print(
        f"{len(every)} splices of the {args.split} clips' {source} at frames "
        f"{', '.join(map(str, POINTS))}; football1280 predictions from {git_sha}\n"
    )
    print(f"| motion break (a cut is over {CUT_BREAK}) | of | break | where |\n|---|---|---|---|")
    for kind, at_splices in weakest.items():
        b, where = min(at_splices)
        print(f"| weakest splice, {kind} | {len(at_splices)} splices | {b:.3f} | {where} |")
    b, where = max(real)
    print(f"| strongest in the real clips | {len(real)} frames | {b:.3f} | {where} |")
    print(f"\ncamera_cuts found {len(every) - len(missed)}/{len(every)} splices; cuts in the real clips: {real_cuts or 'none'}")
    if missed:
        print("missed:", ", ".join(missed))

    print(f"\n| tracking, splices at frame {AT} | IDs across the splice | HOTA | IDF1 |\n|---|---|---|---|")
    rows = [
        ("real clips, for reference", gt, {c: track(preds[c], **TUNED_TRACKER) for c in clips}),
        ("splices, no reset", spliced_gt, plain),
        ("splices, reset at the cuts found", spliced_gt, reset),
    ]
    for label, labels, tracked in rows:
        m = evaluate(labels, tracked)
        across = sum(map(ids_across, tracked.values())) if labels is spliced_gt else "-"
        print(f"| {label} | {across} | {m['track/HOTA']:.3f} | {m['track/IDF1']:.3f} |")


if __name__ == "__main__":
    main()
