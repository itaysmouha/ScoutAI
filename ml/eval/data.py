"""Local copy of the eval set (#22), downloaded from S3 the first time it's needed.

Two splits: "eval" holds the 6 GSR test clips that final numbers are reported on.
"tune" holds 6 GSR valid clips for choosing settings, so tuning never sees the
eval clips (build it with `python ml/data/build_eval_set.py --tune`).
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3

SPLITS = {"eval": "datasets/eval/", "tune": "datasets/tune/"}
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "eval"
SOCCERTRACK = "datasets/soccertrack-v2/"  # built by ml/data/build_soccertrack.py


def ensure_soccertrack(*paths: str) -> list[Path]:
    """Download SoccerTrack v2 files if needed and return their local paths.

    Paths are the dataset's own, e.g. "mot/128057.txt". Only the files asked for
    are fetched, because one full match is 13-20 GB.
    """
    cache = CACHE.parent / "soccertrack-v2"
    s3 = None
    for path in paths:
        dest = cache / path
        if not dest.exists():  # download_file renames into place only when complete
            s3 = s3 or boto3.client("s3")
            dest.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(os.environ["S3_BUCKET"], SOCCERTRACK + path, str(dest))
    return [cache / p for p in paths]


def ensure_eval_set(split: str = "eval") -> list[Path]:
    """Download the split if needed and return its clip folders."""
    prefix = SPLITS[split]
    cache = CACHE.parent / split
    done = cache / ".complete"  # written after a full download, so later runs skip S3
    if not done.exists():
        bucket = os.environ["S3_BUCKET"]
        s3 = boto3.client("s3")
        keys = [
            o["Key"]
            for page in s3.get_paginator("list_objects_v2").paginate(
                Bucket=bucket, Prefix=prefix
            )
            for o in page.get("Contents", [])
        ]
        if not keys:
            raise SystemExit(f"nothing under s3://{bucket}/{prefix}")

        def fetch(key: str) -> None:
            dest = cache / key.removeprefix(prefix)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, key, str(dest))

        with ThreadPoolExecutor(16) as pool:
            list(pool.map(fetch, keys))
        done.touch()
    return sorted(p for p in cache.iterdir() if p.is_dir())
