import io
import json

from ml.data.build_soccertrack import match_files, positions


def test_positions_keeps_one_row_per_labelled_person_per_frame():
    # Shaped like gsr/128057/128057_1st.json (v1.2), trimmed to the fields that matter.
    labels = {
        "info": {"name": "CLPD-128057-1st", "seq_length": 2},
        "images": [{"image_id": "3913000001", "file_name": "000001.jpg"}],
        "annotations": [
            {
                "image_id": "3913000001",
                "track_id": 1,
                "supercategory": "object",
                "category_id": 1,
                "attributes": {
                    "role": "player",
                    "jersey": "15",
                    "team": "right",
                    "player_id": 506459,
                },
                "bbox_image": {
                    "x": 2104,
                    "y": 145,
                    "x_center": 2126.0,
                    "y_center": 164.5,
                    "w": 44,
                    "h": 40,
                },
                "bbox_pitch": {"x_bottom_middle": 3.15, "y_bottom_middle": -19.72},
            },
            {
                "image_id": "3913000001",
                "supercategory": "pitch",
                "category_id": 5,
                "lines": {"Middle line": [{"x": 0.5, "y": 0.2}]},
            },
            {
                "image_id": "3913000002",
                "track_id": 30,
                "supercategory": "object",
                "category_id": 3,
                "attributes": {"role": "referee", "jersey": None, "team": None},
                "bbox_image": {"x": 900.5, "y": 400, "w": 20, "h": 50},
                "bbox_pitch": {"x_bottom_middle": -1.0, "y_bottom_middle": 0.5},
            },
        ],
        "categories": [],
    }

    table = positions(io.BytesIO(json.dumps(labels, indent=4).encode()))

    assert table.to_pylist() == [
        {
            "frame": 1,
            "track_id": 1,
            "player_id": 506459,
            "role": "player",
            "team": "right",
            "jersey": "15",
            "x": 3.15,
            "y": -19.72,
            "box_x": 2104,
            "box_y": 145,
            "box_w": 44,
            "box_h": 40,
        },
        {
            "frame": 2,
            "track_id": 30,
            "player_id": None,
            "role": "referee",
            "team": None,
            "jersey": None,
            "x": -1.0,
            "y": 0.5,
            "box_x": 900.5,
            "box_y": 400,
            "box_w": 20,
            "box_h": 50,
        },
    ]


def test_match_files_keeps_only_the_chosen_matches_files():
    tree = [
        {"type": "directory", "path": "videos/128057", "size": 0},
        {
            "type": "file",
            "path": "videos/128057/128057_panorama_1st_half.mp4",
            "size": 30,
        },
        {"type": "file", "path": "ball/128057_1st_ball.npz", "size": 3},
        {"type": "file", "path": "mot/clips/132831.mp4", "size": 20},
        {"type": "file", "path": "mot/132831.txt", "size": 2},
        {"type": "file", "path": "mot/117092.txt", "size": 2},
        {"type": "file", "path": "README.md", "size": 1},
    ]

    assert match_files(tree, ["128057", "132831"]) == {
        "videos/128057/128057_panorama_1st_half.mp4": 30,
        "ball/128057_1st_ball.npz": 3,
        "mot/clips/132831.mp4": 20,
        "mot/132831.txt": 2,
    }
