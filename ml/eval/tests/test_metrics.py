import json
import re
from dataclasses import replace

import pytest

from ml.eval.ground_truth import load_clip
from ml.eval.metrics import evaluate
from ml.eval.stages import oracle

CATEGORIES = {"player": 1, "goalkeeper": 2, "referee": 3, "ball": 4}
FRAMES = 4


def write_clip(clip_dir):
    """Five objects far apart (so they never overlap) moving right over 4 frames."""
    objects = [  # track_id, class, team, x, size
        (1, "player", "left", 100, 50),
        (2, "player", "right", 400, 50),
        (3, "goalkeeper", "left", 700, 50),
        (4, "referee", None, 1000, 50),
        (5, "ball", None, 1300, 12),
    ]
    clip_dir.mkdir()
    labels = {
        "images": [
            {"image_id": str(f), "file_name": f"{f:06d}.jpg"}
            for f in range(1, FRAMES + 1)
        ],
        "categories": [
            {"supercategory": "object", "id": i, "name": n}
            for n, i in CATEGORIES.items()
        ],
        "annotations": [
            {
                "image_id": str(f),
                "track_id": tid,
                "supercategory": "object",
                "category_id": CATEGORIES[cls],
                "attributes": {"team": team},
                "bbox_image": {"x": x + 10 * f, "y": 300, "w": size, "h": size * 2},
            }
            for f in range(1, FRAMES + 1)
            for tid, cls, team, x, size in objects
        ],
    }
    (clip_dir / "Labels-GameState.json").write_text(json.dumps(labels))
    return clip_dir


@pytest.fixture
def clips(tmp_path):
    dirs = [write_clip(tmp_path / name) for name in ("A", "B")]
    gt = {d.name: load_clip(d) for d in dirs}
    preds = {d.name: oracle(d) for d in dirs}
    return gt, preds


def edit(preds, fn):
    """Apply fn(clip, frame, pred) -> pred | None to every prediction; None drops it."""
    return {
        clip: {
            f: [q for p in ps if (q := fn(clip, f, p)) is not None]
            for f, ps in frames.items()
        }
        for clip, frames in preds.items()
    }


def test_oracle_scores_one_on_every_metric(clips):
    gt, preds = clips
    metrics = evaluate(gt, preds)
    assert {"det/mAP", "det/AP50", "track/HOTA", "track/IDF1", "team/accuracy"} <= set(
        metrics
    )
    assert metrics == pytest.approx(dict.fromkeys(metrics, 1.0))


def test_dropped_track_lowers_detection_and_tracking(clips):
    gt, preds = clips
    m = evaluate(gt, edit(preds, lambda c, f, p: None if p.track_id == 1 else p))
    assert m["det/AP/player"] == pytest.approx(0.5, abs=0.02)  # half the players found
    assert m["det/AP/ball"] == pytest.approx(1.0)
    assert m["track/HOTA"] < 1
    assert m["track/IDF1"] == pytest.approx(64 / 72)  # 32 of 40 boxes: 2*32 / (40 + 32)


def test_id_swap_lowers_association_only(clips):
    gt, preds = clips
    swap = {1: 2, 2: 1}
    m = evaluate(
        gt,
        edit(
            preds,
            lambda c, f, p: (
                replace(p, track_id=swap.get(p.track_id, p.track_id)) if f >= 3 else p
            ),
        ),
    )
    assert m["det/mAP"] == pytest.approx(1.0)
    assert m["track/DetA"] == pytest.approx(1.0)
    assert m["track/AssA"] < 1
    assert m["track/IDF1"] < 1


def test_team_labels_may_be_flipped_per_clip(clips):
    gt, preds = clips
    flip = {"left": "right", "right": "left"}
    flipped_b = edit(
        preds, lambda c, f, p: replace(p, team=flip.get(p.team)) if c == "B" else p
    )
    assert evaluate(gt, flipped_b)["team/accuracy"] == pytest.approx(1.0)

    one_wrong = edit(
        flipped_b,
        lambda c, f, p: (
            replace(p, team="right") if (c, f, p.track_id) == ("A", 1, 1) else p
        ),
    )
    # 24 team boxes (3 per frame x 4 frames x 2 clips), one wrong
    assert evaluate(gt, one_wrong)["team/accuracy"] == pytest.approx(23 / 24)


def test_skips_tracking_and_team_without_those_fields(clips):
    gt, preds = clips
    m = evaluate(gt, edit(preds, lambda c, f, p: replace(p, track_id=None, team=None)))
    assert all(k.startswith("det/") for k in m)


# Scored for every stage: players, goalkeepers and referees together as "person"
PERSON_AND_BALL = [
    "det/AP/person",
    "det/AP50/person",
    "det/AP/ball",
    "det/AP50/ball",
    "det/mAP",
    "det/AP50",
    "det/ball_recall_p85",
    "det/ball_coverage",
    "det/ball_precision",
    "det/ball_continuity",
]


def test_no_detections_scores_zero_instead_of_crashing(clips):
    gt, preds = clips
    m = evaluate(gt, edit(preds, lambda c, f, p: None))
    assert m == dict.fromkeys(PERSON_AND_BALL, 0.0)


def test_coco_classes_are_scored_as_person_and_ball(clips):
    gt, preds = clips
    as_coco = edit(
        preds,
        lambda c, f, p: replace(
            p, cls="ball" if p.cls == "ball" else "person", track_id=None, team=None
        ),
    )
    # No role AP: a COCO model can't tell players from referees
    assert evaluate(gt, as_coco) == pytest.approx(dict.fromkeys(PERSON_AND_BALL, 1.0))


def test_wrong_roles_still_find_every_person(clips):
    gt, preds = clips
    everyone_a_player = edit(
        preds, lambda c, f, p: replace(p, cls="player") if p.cls != "ball" else p
    )
    m = evaluate(gt, everyone_a_player)
    assert m["det/AP/person"] == pytest.approx(1.0)
    assert m["det/AP/referee"] == 0  # every referee box was labelled player


def move_ball(dx):
    return lambda c, f, p: replace(p, x=p.x + dx) if p.cls == "ball" else p


def with_false_ball(preds, score):
    """Add a false ball 500 px from every true one, with this score."""
    return {
        clip: {
            f: ps
            + [replace(p, x=p.x + 500, score=score) for p in ps if p.cls == "ball"]
            for f, ps in frames.items()
        }
        for clip, frames in preds.items()
    }


def test_ball_a_few_pixels_off_still_counts_as_found(clips):
    gt, preds = clips
    m = evaluate(gt, edit(preds, move_ball(8)))  # IoU 0.2 with the 12 px wide ball
    assert m["det/ball_recall_p85"] == 1.0
    assert m["det/AP50/ball"] == 0.0  # box overlap calls the same ball a miss


def test_ball_far_from_the_true_one_is_a_miss(clips):
    gt, preds = clips
    m = evaluate(gt, edit(preds, move_ball(30)))  # beyond the box's longer side (24)
    assert m["det/ball_recall_p85"] == 0.0


def test_false_balls_scored_below_the_true_ones_cost_nothing(clips):
    gt, preds = clips  # oracle balls score 1.0
    assert evaluate(gt, with_false_ball(preds, 0.5))["det/ball_recall_p85"] == 1.0


def test_false_balls_scored_above_the_true_ones_ruin_precision(clips):
    gt, preds = clips
    low = edit(preds, lambda c, f, p: replace(p, score=0.5) if p.cls == "ball" else p)
    m = evaluate(gt, with_false_ball(low, 0.9))  # precision never rises above 0.5
    assert m["det/ball_recall_p85"] == 0.0


def ball_in(clip, frame):
    """Edit that drops the ball prediction in one frame of one clip."""
    return lambda c, f, p: None if (c, f, p.cls) == (clip, frame, "ball") else p


def test_a_lost_ball_lowers_coverage_and_breaks_the_run(clips):
    gt, preds = clips  # 2 clips x 4 frames, a ball in each
    m = evaluate(gt, edit(preds, ball_in("A", 2)))
    assert m["det/ball_coverage"] == pytest.approx(7 / 8)
    assert m["det/ball_precision"] == 1.0  # every ball shown is the ball
    assert m["det/ball_continuity"] == pytest.approx(1 - 1 / 7)  # 1 break, 7 found


def test_a_ball_lost_in_the_first_frame_breaks_nothing(clips):
    gt, preds = clips  # no run had started, so none breaks
    m = evaluate(gt, edit(preds, ball_in("A", 1)))
    assert m["det/ball_coverage"] == pytest.approx(7 / 8)
    assert m["det/ball_continuity"] == 1.0


def test_only_the_top_scoring_ball_counts_for_continuity(clips):
    gt, preds = clips  # oracle balls score 1.0
    below = evaluate(gt, with_false_ball(preds, 0.5))
    assert below["det/ball_coverage"] == below["det/ball_precision"] == 1.0
    above = evaluate(gt, with_false_ball(preds, 1.5))  # outscores every true ball
    assert above["det/ball_coverage"] == above["det/ball_precision"] == 0.0
    assert above["det/ball_continuity"] == 0.0  # nothing found, so no run


def test_a_ball_shown_where_none_is_labelled_lowers_precision(clips):
    gt, preds = clips
    gt["A"][4] = [b for b in gt["A"][4] if b.cls != "ball"]  # ball out of view
    m = evaluate(gt, preds)
    assert m["det/ball_coverage"] == 1.0  # 7 of 7 labelled balls found
    assert m["det/ball_precision"] == pytest.approx(7 / 8)
    assert m["det/ball_continuity"] == 1.0  # an unlabelled frame is no break


def test_metric_names_are_valid_mlflow_names(clips):
    gt, preds = clips
    for name in evaluate(gt, preds):  # MLflow refuses to log anything else
        assert re.fullmatch(r"[\w\-. :/]+", name), name
