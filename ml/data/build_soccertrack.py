"""Copy the SoccerTrack v2 test matches to S3 (#79).

SoccerTrack v2 (CC BY 4.0) is the full-match, fixed-camera source. It's gated on
Hugging Face: accept the terms on the dataset page, then `hf auth login` (or set
HF_TOKEN). Only the benchmark's test matches are copied, M7 (128057) and M9
(132831). Train on M1, M3-M6 and M8 only, and keep M2 and M10 for validation.

Files stream from release v1.2 straight into S3, so nothing lands on local disk,
and keep the dataset's own paths:

    datasets/soccertrack-v2/videos/128057/128057_panorama_1st_half.mp4
    datasets/soccertrack-v2/gsr/128057/128057_1st.json
    datasets/soccertrack-v2/mot/128057.txt   (hand-drawn boxes for mot/clips/128057.mp4)

Each half's GSR labels also get a compact table next to them,
gsr/<match>/<match>_<half>.parquet (columns in positions()). Load one with
pandas.read_parquet(ml.eval.data.ensure_soccertrack(path)[0]). A rerun skips files already in S3 at the same size, and tables already made.

Usage:
    AWS_PROFILE=scoutai-app S3_BUCKET=scoutai-itaysmouha-media python -m ml.data.build_soccertrack
"""

import io
import json
import os
import urllib.request
from collections import defaultdict
from pathlib import Path

import boto3
import ijson
import pyarrow as pa
import pyarrow.parquet as pq
from boto3.s3.transfer import TransferConfig
from botocore.config import Config

from ml.data.build_eval_set import HttpFile

REPO = "datasets/atomscott/soccertrack-v2"
REVISION = "v1.2"  # every label lines up with its video frame from this release on
PREFIX = "datasets/soccertrack-v2"
MATCHES = ["128057", "132831"]  # M7, M9
CHUNK = 64 << 20


def match_files(tree: list[dict], matches: list[str]) -> dict[str, int]:
    """Map path to size for each file in a Hugging Face tree listing that belongs
    to one of the matches (the id is a folder or starts a file name)."""
    return {
        f["path"]: f["size"]
        for f in tree
        if f["type"] == "file" and any(f"/{m}" in f"/{f['path']}" for m in matches)
    }


def positions(f) -> pa.Table:
    """One row per labelled person per frame from a GSR JSON stream.

    Each half's JSON is ~2.7 GB, too big for json.loads on a 16 GB Mac, so it's
    parsed as a stream. Columns: frame (1-based), track_id (per half), player_id
    (same player across halves), role, team (left/right, per half), jersey, x/y
    (feet on the pitch in metres, origin at the centre spot) and the box in the
    panorama in pixels (box_x/box_y top-left, box_w/box_h).
    """
    cols = defaultdict(list)
    for a in ijson.items(f, "annotations.item", use_float=True):
        if a["supercategory"] != "object":
            continue  # pitch lines and camera
        attrs, feet, box = a["attributes"], a["bbox_pitch"], a["bbox_image"]
        row = {
            "frame": int(a["image_id"][-6:]),  # SoccerNet ids end in the frame number
            "track_id": a["track_id"],
            "player_id": attrs.get("player_id"),
            "role": attrs["role"],
            "team": attrs.get("team"),
            "jersey": attrs.get("jersey"),
            "x": feet["x_bottom_middle"],
            "y": feet["y_bottom_middle"],
            "box_x": box["x"],
            "box_y": box["y"],
            "box_w": box["w"],
            "box_h": box["h"],
        }
        for k, v in row.items():
            cols[k].append(v)
    return pa.table(cols)


def main() -> None:
    token = os.environ.get("HF_TOKEN") or (
        (Path.home() / ".cache/huggingface/token").read_text().strip()
    )
    auth = {"Authorization": f"Bearer {token}"}
    tree_url = f"https://huggingface.co/api/{REPO}/tree/{REVISION}?recursive=1"
    with urllib.request.urlopen(urllib.request.Request(tree_url, headers=auth)) as r:
        files = match_files(json.load(r), MATCHES)

    # A stalled part is retried on its own instead of failing a multi-GB upload.
    s3 = boto3.client(
        "s3", config=Config(retries={"mode": "standard", "max_attempts": 10})
    )
    bucket = os.environ["S3_BUCKET"]
    copied = {
        o["Key"]: o["Size"]
        for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=f"{PREFIX}/"
        )
        for o in page.get("Contents", [])
    }
    for path, size in sorted(files.items(), key=lambda f: f[1]):  # small files first
        key = f"{PREFIX}/{path}"
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{path}"
        if copied.get(key) == size:
            print(f"{path}: already copied", flush=True)
        else:
            s3.upload_fileobj(
                io.BufferedReader(HttpFile(url, auth), buffer_size=CHUNK),
                bucket,
                key,
                Config=TransferConfig(multipart_chunksize=CHUNK),
            )
            print(f"{path}: {size / 1e9:.2f} GB -> s3://{bucket}/{key}", flush=True)
        table_key = key.removesuffix(".json") + ".parquet"
        if path.startswith("gsr/") and table_key not in copied:
            table = positions(io.BufferedReader(HttpFile(url, auth), buffer_size=CHUNK))
            buf = io.BytesIO()
            pq.write_table(table, buf)
            s3.put_object(Bucket=bucket, Key=table_key, Body=buf.getvalue())
            print(
                f"{path}: {table.num_rows} rows -> s3://{bucket}/{table_key}",
                flush=True,
            )


if __name__ == "__main__":
    main()
