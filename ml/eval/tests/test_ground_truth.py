import json

from ml.eval.ground_truth import Box, load_clip, load_mot


def test_load_mot_groups_rows_by_1_based_frame_as_person_boxes(tmp_path):
    # SoccerTrack v2's MOT files: frame (0-based),id,left,top,width,height,-1,-1,-1,-1
    path = tmp_path / "128057.txt"
    path.write_text(
        "0,7,1840,710,108,242,-1,-1,-1,-1\n"
        "0,8,612.5,540,96,228,-1,-1,-1,-1\n"
        "1,7,1844,708,108,243,-1,-1,-1,-1\n"
    )

    assert load_mot(path) == {
        1: [
            Box(7, "person", None, 1840, 710, 108, 242),
            Box(8, "person", None, 612.5, 540, 96, 228),
        ],
        2: [Box(7, "person", None, 1844, 708, 108, 243)],
    }


def test_load_clip(tmp_path):
    labels = {
        "info": {"name": "SNGS-000"},
        "images": [
            {"image_id": "1000001", "file_name": "000001.jpg"},
            {"image_id": "1000002", "file_name": "000002.jpg"},
        ],
        "categories": [
            {"supercategory": "object", "id": 1, "name": "player"},
            {"supercategory": "object", "id": 4, "name": "ball"},
            {"supercategory": "pitch", "id": 5, "name": "pitch"},
        ],
        "annotations": [
            {
                "image_id": "1000001",
                "track_id": 7,
                "supercategory": "object",
                "category_id": 1,
                "attributes": {"role": "player", "jersey": "4", "team": "left"},
                "bbox_image": {"x": 136, "y": 520, "w": 51, "h": 135},
            },
            {
                "image_id": "1000001",
                "track_id": 9,
                "supercategory": "object",
                "category_id": 4,
                "attributes": {"role": "ball", "jersey": None, "team": None},
                "bbox_image": {"x": 900, "y": 400, "w": 12, "h": 12},
            },
            {
                "image_id": "1000001",
                "supercategory": "pitch",
                "category_id": 5,
                "lines": {},
            },
        ],
    }
    (tmp_path / "Labels-GameState.json").write_text(json.dumps(labels))

    frames = load_clip(tmp_path)

    assert frames == {
        1: [
            Box(7, "player", "left", 136, 520, 51, 135),
            Box(9, "ball", None, 900, 400, 12, 12),
        ],
        2: [],
    }
