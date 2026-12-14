import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

import pipeline
from metrics_schema import Metrics
from pipeline import detect, download, frames, summarise, track, views


def detections(rows: list[dict], frames: int, fps: float) -> pa.Table:
    """A detect-stage table: one row per box, with the video's frame count and
    fps in the file metadata."""
    boxes = [{"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0, **r} for r in rows]
    return pa.Table.from_pylist(
        boxes, metadata={"frames": str(frames), "fps": str(fps)}
    )


def shots(grass: list[float], height: float = 1000.0) -> pa.Table:
    """A views-stage table for one shot (no cuts) with this grass per frame."""
    rows = [{"frame": f, "break": 0.0, "grass": g} for f, g in enumerate(grass, start=1)]
    return pa.Table.from_pylist(rows, metadata={"height": str(height)})


PITCH = 0.6  # a main-camera frame's grass share


# Frame 1 has no boxes. Frame 2 counts 2 (goalkeeper, referee); the ball and
# the 0.1 player are left out. Frame 3 counts 5. Median of [0, 2, 5] = 2.
ROWS = [
    {"frame": 2, "cls": "goalkeeper", "score": 0.5},
    {"frame": 2, "cls": "referee", "score": 0.25},
    {"frame": 2, "cls": "ball", "score": 0.9},
    {"frame": 2, "cls": "player", "score": 0.1},
    *({"frame": 3, "cls": "player", "score": 0.9} for _ in range(5)),
]


def test_summary_is_the_median_people_per_frame_over_every_frame():
    metrics = summarise("job-1", detections(ROWS, frames=3, fps=2.0), shots([PITCH] * 3))

    parsed = Metrics.model_validate(json.loads(json.dumps(metrics)))  # as stored in S3
    assert parsed.jobId == "job-1"
    assert metrics["summary"] == {
        "playersDetected": 2,
        "frames": 3,
        "durationSeconds": 1.5,
    }
    assert "teams" not in metrics and "topPlayers" not in metrics  # no stub values


@pytest.mark.parametrize("change", [{"schemaVersion": 2}, {"unknownField": 1}])
def test_metrics_model_rejects_other_versions_and_unknown_fields(change):
    metrics = summarise("job-1", detections(ROWS, frames=3, fps=2.0), shots([PITCH] * 3))

    with pytest.raises(ValidationError):
        Metrics.model_validate({**metrics, **change})


def test_summary_counts_people_on_main_camera_frames_only():
    # Frames 4-6 are a crowd shot after a cut, with 9 people each. On every
    # frame the median would be 7; on frames 1-3 only it stays 2 (#80).
    crowd = [{"frame": f, "cls": "player", "score": 0.9} for f in (4, 5, 6) for _ in range(9)]
    table = shots([PITCH] * 3 + [0.0] * 3)
    table = table.set_column(1, "break", pa.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))

    metrics = summarise("job-1", detections(ROWS + crowd, frames=6, fps=2.0), table)

    assert metrics["summary"] == {"playersDetected": 2, "frames": 6, "durationSeconds": 3.0}


def test_summary_leaves_out_people_when_no_frame_is_the_main_camera():
    metrics = summarise("job-1", detections(ROWS, frames=3, fps=2.0), shots([0.0] * 3))

    assert metrics["summary"] == {"frames": 3, "durationSeconds": 1.5}


def test_views_saves_each_frames_break_and_grass_and_the_frame_height(tmp_path):
    video = tmp_path / "clip.mp4"
    green = cv2.cvtColor(np.uint8([[[50, 200, 150]]]), cv2.COLOR_HSV2BGR)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for colour in (green, green, np.uint8([[[128, 128, 128]]])):
        writer.write(np.tile(colour, (48, 64, 1)))
    writer.release()
    out = tmp_path / "views.parquet"

    table = views(video, out)

    assert table["frame"].to_pylist() == [1, 2, 3]
    assert table["grass"].to_pylist() == pytest.approx([1.0, 1.0, 0.0], abs=0.05)
    assert table.schema.metadata[b"height"] == b"48.0"
    assert views(tmp_path / "missing.mp4", out).to_pylist() == table.to_pylist()  # reused


class FakeS3:
    def __init__(self, body: bytes):
        self.body = body

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.body)


def test_download_reuses_a_finished_download(tmp_path):
    first = download(FakeS3(b"video"), "bucket", "uploads/job-1.mp4", tmp_path)
    again = download(FakeS3(b"other"), "bucket", "uploads/job-1.mp4", tmp_path)

    assert first == again
    assert again.read_bytes() == b"video"


def test_detect_reuses_saved_detections_without_the_video(tmp_path):
    out = tmp_path / "detections.parquet"
    pq.write_table(detections(ROWS, frames=3, fps=2.0), out)

    table = detect(tmp_path / "missing.mp4", out)

    assert table.to_pylist() == pq.read_table(out).to_pylist()
    assert table.schema.metadata[b"frames"] == b"3"



def test_track_saves_each_detection_with_its_track_id(tmp_path):
    # Two players moving right. Frame 2 has no boxes, so it has no rows.
    rows = [
        {"frame": f, "cls": "player", "score": 0.9, "x": x + 5.0 * f, "y": 300.0, "w": 50.0, "h": 100.0}
        for f in (1, 3)
        for x in (100.0, 900.0)
    ]

    table = track(
        detections(rows, frames=3, fps=25.0),
        views(write_video(tmp_path / "clip.mp4", 3), tmp_path / "views.parquet"),
        tmp_path / "tracks.parquet",
    )

    saved = pq.read_table(tmp_path / "tracks.parquet")
    assert saved.to_pylist() == table.to_pylist()
    assert sorted(r["frame"] for r in saved.to_pylist()) == [1, 1, 3, 3]
    left = {r["track_id"] for r in saved.to_pylist() if r["x"] < 500}
    right = {r["track_id"] for r in saved.to_pylist() if r["x"] >= 500}
    assert len(left) == len(right) == 1 and left != right
    assert saved.schema.metadata[b"frames"] == b"3"  # later stages need it too


def test_track_uses_the_tuned_settings(tmp_path):
    # Stock ByteTrack starts a track from a 0.3 box; the settings tuned in #31
    # only start one from 0.39, so an unsure box on its own gets no track.
    rows = [
        {"frame": f, "cls": "player", "score": 0.3, "x": 100.0 + 5.0 * f, "y": 300.0, "w": 50.0, "h": 100.0}
        for f in (1, 2, 3)
    ]

    table = track(
        detections(rows, frames=3, fps=25.0),
        views(write_video(tmp_path / "clip.mp4", 3), tmp_path / "views.parquet"),
        tmp_path / "tracks.parquet",
    )

    assert table.num_rows == 0


def test_track_reuses_saved_tracks(tmp_path):
    out = tmp_path / "tracks.parquet"
    pq.write_table(pa.Table.from_pylist([{"frame": 1, "track_id": 7}]), out)

    table = track(detections(ROWS, frames=3, fps=2.0), shots([PITCH] * 3), out)

    assert table.to_pylist() == [{"frame": 1, "track_id": 7}]


def test_track_restarts_at_a_camera_cut_in_the_video(tmp_path):
    # Frames 1-2 show one textured picture and 3-4 another: a cut at frame 3.
    # A player standing in the same spot on both sides is in two shots, so
    # gets two IDs (#33).
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for seed in (0, 0, 1, 1):
        noise = np.random.default_rng(seed).integers(0, 256, (180, 320), dtype=np.uint8)
        writer.write(cv2.cvtColor(cv2.GaussianBlur(noise, (0, 0), 3), cv2.COLOR_GRAY2BGR))
    writer.release()
    rows = [
        {"frame": f, "cls": "player", "score": 0.9, "x": 100.0, "y": 300.0, "w": 50.0, "h": 100.0}
        for f in (1, 2, 3, 4)
    ]

    table = track(
        detections(rows, frames=4, fps=25.0), views(video, tmp_path / "views.parquet"), tmp_path / "tracks.parquet"
    )

    ids = {r["frame"]: r["track_id"] for r in table.to_pylist()}
    assert ids[1] == ids[2] != ids[3] == ids[4]


def write_video(path: Path, n: int) -> Path:
    """An n-frame 25 fps mp4."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for i in range(n):
        writer.write(np.full((48, 64, 3), i * 40, np.uint8))
    writer.release()
    return path


class FakeYOLO:
    """Finds one player in the first frame and nothing after, with Ultralytics'
    result shape (boxes as corner coordinates plus class ids, and names)."""

    def __init__(self, weights):
        self.seen = 0

    def predict(self, frame, **settings):
        self.seen += 1
        n = 1 if self.seen == 1 else 0
        boxes = SimpleNamespace(
            xyxy=np.array([[10.0, 20.0, 30.0, 60.0]] * n).reshape(n, 4),
            conf=np.array([0.9] * n),
            cls=np.array([0.0] * n),
        )
        return [SimpleNamespace(boxes=boxes, names={0: "player"})]


def test_detect_numbers_frames_from_1_and_saves_frame_count_and_fps(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "football_weights", lambda: "unused.pt")
    monkeypatch.setattr(pipeline, "YOLO", FakeYOLO)

    table = detect(write_video(tmp_path / "clip.mp4", 5), tmp_path / "detections.parquet")

    assert table.to_pylist() == [
        {"frame": 1, "cls": "player", "score": pytest.approx(0.9), "x": 10.0, "y": 20.0, "w": 20.0, "h": 40.0}
    ]
    assert table.schema.metadata[b"frames"] == b"5"
    assert float(table.schema.metadata[b"fps"]) == 25.0


def bright_yolo(seen: list, fail_on: int | None = None):
    """A YOLO that finds one player per frame at x = the frame's brightness, so
    a run that resumed at the wrong frame saves different boxes. Each predict
    call is counted in seen, and call number fail_on raises, as if the worker
    were killed there."""

    class BrightYOLO:
        def __init__(self, weights):
            pass

        def predict(self, frame, **settings):
            seen.append(1)
            if len(seen) == fail_on:
                raise RuntimeError("killed")
            x = float(frame.mean())
            boxes = SimpleNamespace(
                xyxy=np.array([[x, 0.0, x + 1.0, 1.0]]), conf=np.array([0.9]), cls=np.array([0.0])
            )
            return [SimpleNamespace(boxes=boxes, names={0: "player"})]

    return BrightYOLO


@pytest.fixture
def chunks_of_2(monkeypatch):
    monkeypatch.setattr(pipeline, "football_weights", lambda: "unused.pt")
    monkeypatch.setattr(pipeline, "CHUNK", 2)


def test_detect_resumes_after_the_last_saved_chunk(tmp_path, monkeypatch, chunks_of_2):
    video = write_video(tmp_path / "clip.mp4", 5)
    monkeypatch.setattr(pipeline, "YOLO", bright_yolo([]))
    straight = detect(video, tmp_path / "straight.parquet")
    out = tmp_path / "detections.parquet"

    # Killed on frame 4: frames 1-2 were saved as a chunk, frame 3 was not.
    monkeypatch.setattr(pipeline, "YOLO", bright_yolo([], fail_on=4))
    with pytest.raises(RuntimeError, match="killed"):
        detect(video, out)
    seen = []
    monkeypatch.setattr(pipeline, "YOLO", bright_yolo(seen))
    table = detect(video, out)

    assert len(seen) == 3  # frames 3-5 only
    assert table.to_pylist() == straight.to_pylist()
    assert table.schema.metadata[b"frames"] == b"5"
    assert not (tmp_path / "detections").exists()  # the chunks go once merged


def test_detect_finishes_from_saved_chunks_with_none_left_to_detect(tmp_path, monkeypatch, chunks_of_2):
    # 4 frames in chunks of 2: both chunks were saved, then the worker was
    # killed while merging them.
    video, out = write_video(tmp_path / "clip.mp4", 4), tmp_path / "detections.parquet"
    save = pipeline.save

    def killed_while_merging(table, path):
        if path == out:
            raise RuntimeError("killed")
        save(table, path)

    monkeypatch.setattr(pipeline, "YOLO", bright_yolo([]))
    monkeypatch.setattr(pipeline, "save", killed_while_merging)
    with pytest.raises(RuntimeError, match="killed"):
        detect(video, out)
    monkeypatch.setattr(pipeline, "save", save)
    seen = []
    monkeypatch.setattr(pipeline, "YOLO", bright_yolo(seen))
    table = detect(video, out)

    assert seen == []
    assert table["frame"].to_pylist() == [1, 2, 3, 4]
    assert table.schema.metadata[b"frames"] == b"4"


def test_detect_reports_progress_after_each_chunk(tmp_path, monkeypatch, chunks_of_2):
    monkeypatch.setattr(pipeline, "YOLO", bright_yolo([]))
    reported = []

    detect(write_video(tmp_path / "clip.mp4", 5), tmp_path / "detections.parquet", reported.append)

    # 95% of 2/5, 4/5 and 5/5 of the frames: tracking takes the last 5%.
    assert reported == [38, 76, 95]


def test_detect_rejects_a_video_without_a_frame_rate_before_detecting(tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")

    with pytest.raises(ValueError, match="frame rate"):
        detect(junk, tmp_path / "detections.parquet")


def test_frames_decodes_every_frame(tmp_path):
    decoded = list(frames(write_video(tmp_path / "clip.mp4", 5)))

    assert len(decoded) == 5
    assert decoded[0].shape == (48, 64, 3)


def test_frames_rejects_a_file_that_is_not_a_video(tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")

    with pytest.raises(ValueError, match="junk.mp4"):
        list(frames(junk))
