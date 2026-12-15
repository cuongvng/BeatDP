"""Download a PhysioNet project from its public open-data mirror on AWS S3
(s3://physionet-open, anonymous HTTPS) without the AWS CLI.

Keys are listed with the S3 ListObjectsV2 API; a file is skipped when it
already exists with the listed size, otherwise it is written to .part and
renamed, so interrupted runs resume safely.

Usage:
    python -m prepare.s3_mirror ecg-arrhythmia/1.0.0/ data/external/ecg-arrhythmia
    python -m prepare.s3_mirror ptb-xl/1.0.3/ data/external/ptb-xl --exclude records100/
"""

from __future__ import annotations

import argparse
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BUCKET = "https://physionet-open.s3.amazonaws.com"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def list_keys(prefix):
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = session().get(BUCKET + "/", params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for c in root.findall("s3:Contents", NS):
            keys.append((c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)))
        if root.find("s3:IsTruncated", NS).text != "true":
            return keys
        token = root.find("s3:NextContinuationToken", NS).text


def fetch(key, size, dest: Path):
    if dest.exists() and dest.stat().st_size == size:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(6):
        try:
            r = session().get(f"{BUCKET}/{key}", timeout=120)
            r.raise_for_status()
            if len(r.content) != size:
                raise IOError(f"size {len(r.content)} != {size}")
            part.write_bytes(r.content)
            part.replace(dest)
            return size
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("dest", type=Path)
    ap.add_argument("--exclude", nargs="*", default=[], help="sub-prefixes (relative to prefix) to skip")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    t0 = time.time()
    keys = [(k, s) for k, s in list_keys(args.prefix)
            if not k.endswith("/") and not any(k[len(args.prefix):].startswith(e) for e in args.exclude)]
    total = sum(s for _, s in keys)
    print(f"{args.prefix}: {len(keys)} files, {total / 1e9:.2f} GB (listed in {time.time() - t0:.0f} s)", flush=True)
    done = got = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch, k, s, args.dest / k[len(args.prefix):]) for k, s in keys]
        for f in as_completed(futs):
            got += f.result()
            done += 1
            if done % 5000 == 0:
                print(f"  {done}/{len(keys)} files, {got / 1e9:.2f} GB new, {time.time() - t0:.0f} s", flush=True)
    print(f"done: {len(keys)} files, {got / 1e9:.2f} GB new, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
