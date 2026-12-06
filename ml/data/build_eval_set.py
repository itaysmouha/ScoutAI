"""Build the eval set (#22): copy chosen SoccerNet GSR-2025 test clips to S3.

Reads only the needed members of the remote test.zip (8.9 GB) with HTTP Range
requests, so nothing is written to local disk. The S3 layout matches SoccerNet's:

    datasets/eval/<clip>/Labels-GameState.json
    datasets/eval/<clip>/img1/000001.jpg ... 000750.jpg

Usage:
    AWS_PROFILE=scoutai-app S3_BUCKET=scoutai-itaysmouha-media python ml/data/build_eval_set.py

With --tune it builds the tuning set instead: GSR valid clips under
datasets/tune/, for choosing settings without touching the eval clips. #26
validated on every 50th frame of the valid split, so tuned numbers carry a
slight model-selection bias; report final numbers on the eval split only.

SoccerNet data is for non-commercial research only: keep it in the private
bucket and never commit it to this repo (decision in #21).
"""

import argparse
import http.client
import io
import os
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import boto3

ZIP_URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{}.zip"
PREFIX = "datasets/eval"
# Two clips from each test-split game (7, 8, 11); none of these games appear in
# train or valid. A mix of set pieces and open play.
CLIPS = ["SNGS-116", "SNGS-123", "SNGS-138", "SNGS-148", "SNGS-190", "SNGS-194"]
# The same shape from the valid split's games (2, 3, 5), for tuning.
TUNE_CLIPS = ["SNGS-025", "SNGS-031", "SNGS-041", "SNGS-050", "SNGS-082", "SNGS-091"]


class _SameHostAuth(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but drop the Authorization header when the host changes,
    so a token for huggingface.co never reaches the CDN it redirects big files to."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new and urlsplit(new.full_url).netloc != urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_open = urllib.request.build_opener(_SameHostAuth).open
TIMEOUT = 60  # seconds without data before a request is retried, not left hanging


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests.

    headers (e.g. a Hugging Face token) go only to the source URL's host.
    """

    def __init__(self, url, headers=None):
        self.source = url
        self.headers = headers or {}
        self.url, self.size = self._resolve()
        self.pos = 0

    def _resolve(self):
        with _open(
            urllib.request.Request(self.source, method="HEAD", headers=self.headers),
            timeout=TIMEOUT,
        ) as r:
            return r.url, int(r.headers["Content-Length"])  # CDN URL if redirected

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[
            whence
        ] + offset
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        # Long builds see dropped connections, Wi-Fi outages and expired URLs:
        # 8 tries wait out about 2 minutes.
        for attempt in range(8):
            try:
                if attempt:
                    self.url, _ = self._resolve()  # a fresh signed URL
                headers = {"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
                if urlsplit(self.url).netloc == urlsplit(self.source).netloc:
                    headers |= self.headers  # not redirected, e.g. a small hub file
                with _open(
                    urllib.request.Request(self.url, headers=headers), timeout=TIMEOUT
                ) as r:
                    data = r.read()
                break
            except (http.client.IncompleteRead, urllib.error.URLError, OSError):
                if attempt == 7:
                    raise
                time.sleep(2**attempt)
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="build the tuning set")
    tune = parser.parse_args().tune
    url = ZIP_URL.format("valid" if tune else "test")
    prefix, clips = ("datasets/tune", TUNE_CLIPS) if tune else (PREFIX, CLIPS)

    s3 = boto3.client("s3")
    bucket = os.environ["S3_BUCKET"]
    # A large buffer turns the clip's many small, in-order member reads into a few big requests.
    zf = zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=64 << 20))
    with ThreadPoolExecutor(16) as pool:
        for clip in clips:
            members = sorted(
                (
                    i
                    for i in zf.infolist()
                    if i.filename.startswith(f"{clip}/") and not i.is_dir()
                ),
                key=lambda i: i.header_offset,
            )
            if not members:
                raise SystemExit(f"{clip} not found in {url}")
            done = sum(
                len(page.get("Contents", []))
                for page in s3.get_paginator("list_objects_v2").paginate(
                    Bucket=bucket, Prefix=f"{prefix}/{clip}/"
                )
            )
            if done == len(members):  # uploaded by an earlier, interrupted run
                print(f"{clip}: already complete, skipped")
                continue
            uploads = [
                pool.submit(
                    s3.put_object,
                    Bucket=bucket,
                    Key=f"{prefix}/{m.filename}",
                    Body=zf.read(m),
                )
                for m in members
            ]
            for u in uploads:
                u.result()
            print(f"{clip}: {len(members)} files -> s3://{bucket}/{prefix}/{clip}/")


if __name__ == "__main__":
    main()
