import torch
from ultralytics.engine.results import Boxes

from ml.eval.stages import COCO_IDS, Pred, top_ball, yolo_preds


def boxes(*rows):
    # One row per box: x1, y1, x2, y2, confidence, class id
    return Boxes(torch.tensor(rows), orig_shape=(1080, 1920))


def test_coco_boxes_become_person_and_ball_preds():
    # COCO class 0 is person, 32 is sports ball
    assert yolo_preds(
        boxes(
            [100.0, 300.0, 150.0, 400.0, 0.5, 0.0],
            [900.0, 500.0, 912.0, 512.0, 0.25, 32.0],
        ),
        COCO_IDS,
    ) == [
        Pred("person", 0.5, 100, 300, 50, 100),
        Pred("ball", 0.25, 900, 500, 12, 12),
    ]


def test_fine_tuned_boxes_keep_their_football_roles():
    # The fine-tuned model's names, in gsr_to_yolo.CLASSES order
    names = {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}
    assert yolo_preds(
        boxes(
            [100.0, 300.0, 150.0, 400.0, 0.75, 2.0],
            [900.0, 500.0, 912.0, 512.0, 0.5, 3.0],
        ),
        names,
    ) == [
        Pred("referee", 0.75, 100, 300, 50, 100),
        Pred("ball", 0.5, 900, 500, 12, 12),
    ]


def test_top_ball_keeps_every_person_and_only_the_best_ball():
    people = [Pred("player", 0.9, 0, 0, 10, 20), Pred("referee", 0.8, 50, 0, 10, 20)]
    balls = [
        Pred("ball", s, 100 + 50 * i, 0, 12, 12) for i, s in enumerate([0.2, 0.7, 0.4])
    ]
    assert top_ball(people + balls) == people + [balls[1]]
    assert top_ball(people) == people
