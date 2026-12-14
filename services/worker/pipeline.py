"""The analysis pipeline: download → decode → detect → views → track → summarise.

Each slow stage saves its output in the job's folder, .cache/jobs/<jobId>/, and
is skipped when that file already exists. So a retried job doesn't download or
detect again, and tracking (#30) can re-run on saved detections.
"""

import shutil
from collections.abc import Callable, Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import batched, tee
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
    grass_share,
    main_camera,
    motion_breaks,
    person_heights,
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
# Detections are saved every CHUNK frames, so a restarted worker loses at most
# one chunk: a minute of 25 fps video, about 3.5 minutes of work on an M2 (#29).
CHUNK = 1500
PEOPLE = ["player", "goalkeeper", "referee"]
SCHEMA = pa.schema(
    [("frame", pa.int32()), ("cls", pa.string())]
    + [(k, pa.float32()) for k in ("score", "x", "y", "w", "h")]
)
TRACKS = SCHEMA.append(pa.field("track_id", pa.int32()))
VIEWS = pa.schema([("frame", pa.int32()), ("break", pa.float64()), ("grass", pa.float64())])  # float64: float32(0.4) > CUT_BREAK


def run_pipeline(
    job_id: str, s3, bucket: str, key: str, progress: Callable[[int], None]
) -> tuple[dict, bytes]:
    """Analyse s3://bucket/key and return the metrics JSON and the output file.
    progress is called with the percentage of the job done as it goes."""
    work = JOBS / job_id
    video = download(s3, bucket, key, work)
    dets = detect(video, work / "detections.parquet", progress)
    shots = views(video, work / "views.parquet")
    track(dets, shots, work / "tracks.parquet")  # used by the player metrics to come
    metrics = summarise(job_id, dets, shots)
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


def frames(video: Path, start: int = 0) -> Iterator[np.ndarray]:
    """Decode the video one frame at a time, in the BGR order Ultralytics
    expects, from frame start + 1. The skipped frames are grabbed but not
    converted, which is cheaper than reading them and always lands on the
    exact frame, which seeking doesn't promise for every codec."""
    cap = cv2.VideoCapture(str(video))
    for _ in range(start):
        cap.grab()
    ok, frame = cap.read()
    if not ok and not start:
        raise ValueError(f"no frames could be decoded from {video.name}")
    while ok:
        yield frame
        ok, frame = cap.read()
    cap.release()


def detect(video: Path, out: Path, progress: Callable[[int], None] = lambda pct: None) -> pa.Table:
    """Run the #26 football model on every frame and save one row per box.
    Frames are numbered from 1, as in the eval labels; frames with no boxes
    have no rows, so the frame count and fps go in the file metadata.

    Boxes are saved CHUNK frames at a time in a folder named after out, and a
    rerun starts after the last saved chunk, so a restarted worker carries on
    where it stopped (#29). The chunks are merged into out at the end. After
    each chunk, progress gets the job's percentage done: detection is about
    95% of a job's time, and tracking the rest."""
    if not out.exists():
        # Checked first, so a video that can't be timed fails before hours of
        # detection rather than after.
        cap = cv2.VideoCapture(str(video))
        fps, total = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not fps > 0:
            raise ValueError(f"can't read the frame rate of {video.name}")
        model, device = YOLO(football_weights()), pick_device()
        parts = out.with_suffix("")
        parts.mkdir(exist_ok=True)
        done = len(list(parts.glob("*.parquet")))
        if done:
            print(f"Resuming detection after {done} saved chunks, at frame {done * CHUNK + 1}")
        for i, chunk in enumerate(batched(frames(video, done * CHUNK), CHUNK), start=done):
            rows = []
            for n, frame in enumerate(chunk, start=i * CHUNK + 1):
                r = model.predict(
                    frame, conf=DETECT_CONF, imgsz=IMGSZ, device=device, verbose=False
                )[0]
                rows += [
                    {"frame": n, "cls": p.cls, "score": p.score, "x": p.x, "y": p.y, "w": p.w, "h": p.h}
                    for p in yolo_preds(r.boxes, r.names)
                ]
            meta = {"frames": str(n), "fps": str(fps)}
            save(pa.Table.from_pylist(rows, SCHEMA.with_metadata(meta)), parts / f"{i:05d}.parquet")
            if total > 0:  # some containers don't store a frame count
                progress(min(95, int(95 * n / total)))
        # The last chunk's metadata has the frame count of the whole video.
        tables = [pq.read_table(p) for p in sorted(parts.glob("*.parquet"))]
        save(pa.concat_tables(tables).replace_schema_metadata(tables[-1].schema.metadata), out)
        shutil.rmtree(parts)
    return pq.read_table(out)


def views(video: Path, out: Path) -> pa.Table:
    """Each frame's motion break, for camera cuts (#33), and grass share, for
    the main-camera check (#80), from one more pass over the video, with the
    frame height in the file metadata. It's a pass of its own so the
    detections file stays as it was; on SNGS-116 it took 10 s to
    detection's 192 s (#80)."""
    if not out.exists():
        moving, colours = tee(frames(video))  # zip below keeps them in step
        rows = [
            {"frame": f, "break": b, "grass": g}
            for f, (b, g) in enumerate(zip(motion_breaks(moving), grass_share(colours)), start=1)
        ]
        height = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_HEIGHT)
        save(pa.Table.from_pylist(rows, VIEWS.with_metadata({"height": str(height)})), out)
    return pq.read_table(out)


def track(dets: pa.Table, shots: pa.Table, out: Path) -> pa.Table:
    """Add each detection's ByteTrack ID (#30) as a track_id column. Boxes the
    tracker drops are left out (see ml.eval.stages.track), so there are fewer
    rows than detections; the frame count and fps carry over. Tracking starts
    afresh at each camera cut (#33) in shots, from views()."""
    if not out.exists():
        cuts = camera_cuts(shots["break"].to_pylist())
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
        save(pa.Table.from_pylist(rows, TRACKS.with_metadata(dets.schema.metadata)), out)
    return pq.read_table(out)


def save(table: pa.Table, out: Path) -> None:
    """Write via a temporary file, so a crash mid-write leaves no half file at out."""
    tmp = out.with_suffix(".tmp")
    pq.write_table(table, tmp)
    tmp.rename(out)


def summarise(job_id: str, dets: pa.Table, shots: pa.Table) -> dict:
    """The metrics JSON. Only the summary is real so far; team and player
    metrics need tracking and team assignment. Duration is frames / fps, so
    it's approximate for variable-frame-rate (phone) video. People are
    counted on the main camera's frames only (#80), and not at all if there
    are none."""
    n = int(dets.schema.metadata[b"frames"])
    fps = float(dets.schema.metadata[b"fps"])
    people = dets.filter(pc.field("cls").isin(PEOPLE) & (pc.field("score") >= COUNT_CONF))
    heights = person_heights(
        zip(people["frame"].to_pylist(), people["h"].to_pylist()),
        n,
        float(shots.schema.metadata[b"height"]),
    )
    cuts = camera_cuts(shots["break"].to_pylist())
    main = np.array(main_camera(shots["grass"].to_pylist(), heights, cuts), dtype=bool)
    per_frame = np.bincount(people["frame"].to_numpy(), minlength=n + 1)[1:][main]
    return Metrics(
        jobId=job_id,
        generatedAt=datetime.now(timezone.utc).isoformat(),
        summary={
            "playersDetected": round(float(np.median(per_frame))) if main.any() else None,
            "frames": n,
            "durationSeconds": round(n / fps, 2),
        },
    ).model_dump(exclude_none=True)  # omit unset fields, as the frontend's optional types expect
