"""The analysis pipeline: download → decode → detect → track → summarise.

Each slow stage saves its output in the job's folder, .cache/jobs/<jobId>/, and
is skipped when that file already exists. So a retried job doesn't download or
detect again, and tracking (#30) can re-run on saved detections.
"""

from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from ultralytics import YOLO

from metrics_schema import Metrics
from ml.eval.data import CACHE
from ml.eval.stages import (
    TUNED_TRACKER,
    Pred,
    camera_cuts,
    football_weights,
    motion_breaks,
    pick_device,
    yolo_preds,
)
from ml.eval.stages import track as bytetrack

JOBS = CACHE.parent / "jobs"
IMGSZ = 1280  # the size the #26 model was trained and scored at
# Lowest score saved. Stock ByteTrack (#30) uses boxes down to 0.1 in its
# second pass; the tuned settings (#31) use none below 0.17.
DETECT_CONF = 0.1
# People per frame counts boxes from this score up; on the tune split it matched
# the labelled median count best (#28). Referees are counted too, because the
# detector calls some teams' players referees (#26), until team assignment
# decides roles.
COUNT_CONF = 0.2
PEOPLE = ["player", "goalkeeper", "referee"]
SCHEMA = pa.schema(
    [("frame", pa.int32()), ("cls", pa.string())]
    + [(k, pa.float32()) for k in ("score", "x", "y", "w", "h")]
)
TRACKS = SCHEMA.append(pa.field("track_id", pa.int32()))


def run_pipeline(job_id: str, s3, bucket: str, key: str) -> tuple[dict, bytes]:
    """Analyse s3://bucket/key and return the metrics JSON and the output file."""
    work = JOBS / job_id
    video = download(s3, bucket, key, work)
    dets = detect(video, work / "detections.parquet")
    track(dets, video, work / "tracks.parquet")  # used by the player metrics to come
    metrics = summarise(job_id, dets)
    # The annotated video comes in a later epic.
    output = f"Placeholder output for job {job_id}\nInput: s3://{bucket}/{key}\n"
    return metrics, output.encode()


def download(s3, bucket: str, key: str, work: Path) -> Path:
    """Fetch the input video once. download_file writes to a temporary name and
    renames it when done, so an interrupted download never looks finished."""
    video = work / f"input{Path(key).suffix}"
    if not video.exists():
        work.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, key, str(video))
    return video


def frames(video: Path) -> Iterator[np.ndarray]:
    """Decode the video one frame at a time, in the BGR order Ultralytics expects."""
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"no frames could be decoded from {video.name}")
    while ok:
        yield frame
        ok, frame = cap.read()
    cap.release()


def detect(video: Path, out: Path) -> pa.Table:
    """Run the #26 football model on every frame and save one row per box.
    Frames are numbered from 1, as in the eval labels; frames with no boxes
    have no rows, so the frame count and fps go in the file metadata."""
    if not out.exists():
        # Checked first, so a video that can't be timed fails before hours of
        # detection rather than after.
        fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
        if not fps > 0:
            raise ValueError(f"can't read the frame rate of {video.name}")
        model, device = YOLO(football_weights()), pick_device()
        rows, n = [], 0
        for n, frame in enumerate(frames(video), start=1):
            r = model.predict(
                frame, conf=DETECT_CONF, imgsz=IMGSZ, device=device, verbose=False
            )[0]
            rows += [
                {"frame": n, "cls": p.cls, "score": p.score, "x": p.x, "y": p.y, "w": p.w, "h": p.h}
                for p in yolo_preds(r.boxes, r.names)
            ]
        save(rows, SCHEMA.with_metadata({"frames": str(n), "fps": str(fps)}), out)
    return pq.read_table(out)


def track(dets: pa.Table, video: Path, out: Path) -> pa.Table:
    """Add each detection's ByteTrack ID (#30) as a track_id column. Boxes the
    tracker drops are left out (see ml.eval.stages.track), so there are fewer
    rows than detections; the frame count and fps carry over. Tracking starts
    afresh at each camera cut (#33). Cuts are found by decoding the video
    again rather than during detection, so the detections file stays as it
    was; the extra pass took about 3% of detection's time when measured."""
    if not out.exists():
        cuts = camera_cuts(motion_breaks(frames(video)))
        by_frame: dict[int, list[Pred]] = {}
        for r in dets.to_pylist():
            by_frame.setdefault(r["frame"], []).append(
                Pred(r["cls"], r["score"], r["x"], r["y"], r["w"], r["h"])
            )
        rows = [
            {"frame": f, **asdict(p)}
            for f, ps in bytetrack(by_frame, cuts=cuts, **TUNED_TRACKER).items()
            for p in ps
        ]
        save(rows, TRACKS.with_metadata(dets.schema.metadata), out)
    return pq.read_table(out)


def save(rows: list[dict], schema: pa.Schema, out: Path) -> None:
    """Write via a temporary file, so a crash mid-write leaves no half file at out."""
    tmp = out.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema), tmp)
    tmp.rename(out)


def summarise(job_id: str, dets: pa.Table) -> dict:
    """The metrics JSON. Only the summary is real so far; team and player
    metrics need tracking and team assignment. Duration is frames / fps, so
    it's approximate for variable-frame-rate (phone) video."""
    n = int(dets.schema.metadata[b"frames"])
    fps = float(dets.schema.metadata[b"fps"])
    people = dets.filter(pc.field("cls").isin(PEOPLE) & (pc.field("score") >= COUNT_CONF))
    per_frame = np.bincount(people["frame"].to_numpy(), minlength=n + 1)[1:]
    return Metrics(
        jobId=job_id,
        generatedAt=datetime.now(timezone.utc).isoformat(),
        summary={
            "playersDetected": round(float(np.median(per_frame))),
            "frames": n,
            "durationSeconds": round(n / fps, 2),
        },
    ).model_dump(exclude_none=True)  # omit unset fields, as the frontend's optional types expect
