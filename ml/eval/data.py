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
