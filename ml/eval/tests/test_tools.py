"""Error dump matching, tuner parameter parsing and the compare table."""

import pytest

from ml.eval.compare import table
from ml.eval.cuts import ids_across, splice
from ml.eval.errors import frame_errors
from ml.eval.ground_truth import Box
from ml.eval.metrics import continuity, match_balls
from ml.eval.stages import Pred
from ml.eval.tune import parse_param


def box(cls, x, y=0, w=10, h=20):
    return Box(1, cls, None, x, y, w, h)


def pred(cls, x, score=0.9, y=0, w=10, h=20):
    return Pred(cls, score, x, y, w, h)


def test_frame_errors_sorts_each_mistake():
    gt = [box("player", 0), box("referee", 100), box("ball", 200, w=4, h=4)]
    preds = [
        pred("player", 0),  # correct
        pred("player", 100),  # right box, referee called a player
        pred("player", 300),  # nobody there
        pred("ball", 500, w=4, h=4),  # ball in the wrong place
    ]
    errs = frame_errors(gt, preds, conf=0.3)
    assert errs["missed_ball"] == [gt[2]]
    assert errs["false_ball"] == [preds[3]]
    assert errs["false_person"] == [preds[2]]
    assert errs["missed_person"] == []
    assert errs["role_swap"] == [(gt[1], preds[1])]


def test_frame_errors_matches_balls_by_centre_distance():
    # A 14 px ball: 6 px off is IoU < 0.5 but within the longer side, so found;
    # 20 px off is beyond it, so the ball is missed and the prediction is false.
    near = frame_errors(
        [box("ball", 100, w=14, h=14)], [pred("ball", 106, w=14, h=14)], conf=0.3
    )
    assert near["missed_ball"] == [] and near["false_ball"] == []
    gt, far = box("ball", 300, w=14, h=14), pred("ball", 320, w=14, h=14)
    errs = frame_errors([gt], [far], conf=0.3)
    assert errs["missed_ball"] == [gt]
    assert errs["false_ball"] == [far]


def test_match_balls_lets_each_ball_be_claimed_once_in_score_order():
    gt = [box("ball", 100, w=14, h=14)]
    preds = [pred("ball", 100, score=0.5, w=14, h=14), pred("ball", 104, w=14, h=14)]
    # the lower score comes second, so it finds nothing
    assert match_balls(gt, preds) == [(preds[1], gt[0]), (preds[0], None)]


def test_frame_errors_gives_a_prediction_the_nearest_ball():
    gt = [box("ball", 100, w=14, h=14), box("ball", 106, w=14, h=14)]
    errs = frame_errors(gt, [pred("ball", 105, w=14, h=14)], conf=0.3)
    assert errs["missed_ball"] == [gt[0]]
    assert errs["false_ball"] == []


def test_frame_errors_scores_the_top_ball_at_any_score_like_ball_coverage():
    # The real ball at 0.1 is the frame's top ball, so det/ball_coverage counts it
    # found even though it's under --conf; the weaker false ball isn't shown.
    gt = [box("ball", 100, w=14, h=14)]
    preds = [pred("ball", 100, score=0.1, w=14, h=14), pred("ball", 500, score=0.05)]
    errs = frame_errors(gt, preds, conf=0.3)
    assert errs["missed_ball"] == [] and errs["false_ball"] == []
    assert continuity({"c": {1: gt}}, {"c": {1: preds}})["det/ball_coverage"] == 1.0


def test_frame_errors_calls_a_false_top_ball_a_miss_like_ball_coverage():
    # A false ball outscoring the real one is what the frame shows, so coverage
    # misses the ball and precision counts the false one, whatever the real ball scored.
    gt = [box("ball", 100, w=14, h=14)]
    preds = [pred("ball", 500, score=0.6), pred("ball", 100, score=0.4, w=14, h=14)]
    errs = frame_errors(gt, preds, conf=0.3)
    assert errs["missed_ball"] == gt
    assert errs["false_ball"] == [preds[0]]
    scores = continuity({"c": {1: gt}}, {"c": {1: preds}})
    assert scores["det/ball_coverage"] == 0.0 and scores["det/ball_precision"] == 0.0


def test_frame_errors_ignores_low_scores():
    errs = frame_errors([box("player", 0)], [pred("player", 0, score=0.1)], conf=0.3)
    assert errs["missed_person"] == [box("player", 0)]
    assert errs["false_person"] == []


def test_parse_param():
    assert parse_param("iou=0.4:0.9") == ("iou", ("float", 0.4, 0.9))
    assert parse_param("imgsz=960:1600:int") == ("imgsz", ("int", 960, 1600))
    assert parse_param("augment=true,false") == ("augment", ("choice", [True, False]))
    with pytest.raises(ValueError):
        parse_param("iou")


def test_table_shows_deltas_vs_first_stage():
    runs = [
        {"stage": "a", "git_sha": "1", "date": "d1", "metrics": {"det/mAP": 0.25}},
        {
            "stage": "b",
            "git_sha": "2",
            "date": "d2",
            "metrics": {"det/mAP": 0.5, "det/AP/ball": 0.1},
        },
    ]
    out = table(runs)
    assert "| det/mAP | 0.250 | 0.500 | +0.250 |" in out
    assert "| det/AP/ball | - | 0.100 | - |" in out


def test_splice_takes_the_frames_before_the_cut_from_the_first_clip():
    a = {1: ["a1"], 2: ["a2"], 3: ["a3"]}
    b = {1: ["b1"], 3: ["b3"]}  # frame 2 has no boxes

    assert splice(a, b, at=2) == {1: ["a1"], 3: ["b3"]}


def test_ids_across_counts_ids_seen_on_both_sides_of_the_cut():
    def tracked(*ids):
        return [Pred("player", 0.9, 0, 0, 10, 20, track_id=i) for i in ids]

    frames = {1: tracked(1, 2), 2: tracked(2), 3: tracked(3)}

    assert ids_across(frames, at=2) == 1  # only ID 2
