import io
import json
import zipfile

from PIL import Image

from ml.data.gsr_to_yolo import convert, frames_to_keep, yolo_lines
from ml.eval.ground_truth import Box


def box(cls, x, y, w, h):
    return Box(1, cls, None, x, y, w, h)


def test_boxes_become_class_then_centre_and_size_as_fractions_of_the_frame():
    lines = yolo_lines(
        [box("player", 960, 540, 192, 108), box("ball", 0, 0, 19.2, 10.8)], 1920, 1080
    )
    assert lines == [
        "0 0.550000 0.550000 0.100000 0.100000",
        "3 0.005000 0.005000 0.010000 0.010000",
    ]


def test_boxes_are_clipped_to_the_frame_and_dropped_when_outside_it():
    lines = yolo_lines(
        [
            box("referee", -96, 1026, 192, 108),  # half off the left and bottom edges
            box("goalkeeper", 2000, 100, 50, 50),  # wholly off the right edge
        ],
        1920,
        1080,
    )
    assert lines == ["2 0.025000 0.975000 0.050000 0.050000"]


def test_other_people_are_left_out():
    assert yolo_lines([box("other", 10, 10, 50, 100)], 1920, 1080) == []


def test_keeps_every_nth_frame_that_has_people_labelled():
    labels = {
        "images": [
            {"file_name": f"{f:06d}.jpg", "has_labeled_person": f != 31}
            for f in range(1, 50)
        ]
    }
    assert frames_to_keep(labels, every=15) == [1, 16, 46]


def test_convert_writes_resized_images_labels_and_data_yaml(tmp_path):
    labels = {
        "images": [
            {
                "image_id": str(f),
                "file_name": f"{f:06d}.jpg",
                "has_labeled_person": True,
            }
            for f in (1, 2)
        ],
        "categories": [{"supercategory": "object", "id": 1, "name": "player"}],
        "annotations": [
            {
                "image_id": "1",
                "track_id": 7,
                "supercategory": "object",
                "category_id": 1,
                "attributes": {"team": "left"},
                "bbox_image": {"x": 960, "y": 540, "w": 192, "h": 108},
            }
        ],
    }
    jpeg = io.BytesIO()
    Image.new("RGB", (1920, 1080)).save(jpeg, "JPEG")
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as zf:  # laid out like SoccerNet's split zips
        zf.writestr("SNGS-001/Labels-GameState.json", json.dumps(labels))
        for f in (1, 2):
            zf.writestr(f"SNGS-001/img1/{f:06d}.jpg", jpeg.getvalue())

    convert(zipfile.ZipFile(packed), "train", tmp_path, every=1)

    image = tmp_path / "images/train/SNGS-001_000001.jpg"
    assert Image.open(image).size == (1280, 720)
    assert (tmp_path / "labels/train/SNGS-001_000001.txt").read_text() == (
        "0 0.550000 0.550000 0.100000 0.100000\n"
    )
    # A frame with people labelled but none in view is kept as a background image.
    assert (tmp_path / "labels/train/SNGS-001_000002.txt").read_text() == ""
    assert (
        "names: [player, goalkeeper, referee, ball]"
        in (tmp_path / "data.yaml").read_text()
    )
