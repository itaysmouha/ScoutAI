"""Local copy of the eval set (#22), downloaded from S3 the first time it's needed."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3

PREFIX = "datasets/eval/"
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "eval"
DONE = CACHE / ".complete"  # written after a full download, so later runs skip S3


def ensure_eval_set() -> list[Path]:
    """Download the eval set if needed and return its clip folders."""
    if not DONE.exists():
        bucket = os.environ["S3_BUCKET"]
        s3 = boto3.client("s3")
        keys = [
            o["Key"]
            for page in s3.get_paginator("list_objects_v2").paginate(
                Bucket=bucket, Prefix=PREFIX
            )
            for o in page.get("Contents", [])
        ]

        def fetch(key: str) -> None:
            dest = CACHE / key.removeprefix(PREFIX)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, key, str(dest))

        with ThreadPoolExecutor(16) as pool:
            list(pool.map(fetch, keys))
        DONE.touch()
    return sorted(p for p in CACHE.iterdir() if p.is_dir())
