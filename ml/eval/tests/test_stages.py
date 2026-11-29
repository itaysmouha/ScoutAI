import torch
from ultralytics.engine.results import Boxes

from ml.eval.stages import Pred, coco_preds


def test_coco_boxes_become_person_and_ball_preds():
    # One row per box: x1, y1, x2, y2, confidence, COCO class (0 person, 32 sports ball)
    boxes = Boxes(
        torch.tensor(
            [
                [100.0, 300.0, 150.0, 400.0, 0.5, 0.0],
                [900.0, 500.0, 912.0, 512.0, 0.25, 32.0],
            ]
        ),
        orig_shape=(1080, 1920),
    )
    assert coco_preds(boxes) == [
        Pred("person", 0.5, 100, 300, 50, 100),
        Pred("ball", 0.25, 900, 500, 12, 12),
    ]
