#!/usr/bin/env python3
"""Parallel ranged download of VideoMMMU from its ModelScope mirror, verified against the HF repo's hashes.

lmms-eval/VideoMMMU on the Hugging Face Hub is gated; ModelScope's lmms-lab/VideoMMMU mirrors it. The video
archives are fetched from the mirror's CDN in parallel byte ranges (one TCP stream through the proxy runs at
about 1 MB/s) and kept only if their sha256 equals the one the HF API publishes for the gated repo, so they are
the gated repo's bytes. The mirror's question parquets were re-exported (other bytes and sizes than HF's), so
they are fetched whole and checked by content instead: on 2026-10-18 all 600 Perception and Comprehension
questions equalled an independent copy (lccshunli/VideoMMMU eval_videommmu.json) in stem, options and answer
(scripts/video/check_videommmu.py). The Adaptation parquet (image-bearing questions) is not used.

Usage: fetch_videommmu.py <out dir> [--workers 32] [--chunk-mb 16]
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HF_API = "https://huggingface.co/api/datasets/lmms-eval/VideoMMMU/revision/main?blobs=true"
MIRROR = "https://www.modelscope.cn/api/v1/datasets/lmms-lab/VideoMMMU/repo?Revision=master&FilePath="
QUESTIONS = ("Perception/test-00000-of-00001.parquet", "Comprehension/test-00000-of-00001.parquet")
TIMEOUT = 60


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def cdn_url(name):
    """The signed CDN URL the mirror redirects a file to."""
    opener = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler())
    try:
        with opener.open(urllib.request.Request(MIRROR + name, method="HEAD"), timeout=TIMEOUT):
            return MIRROR + name
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            return e.headers["Location"]
        raise


def fetch_range(box, name, path, start, end):
    for attempt in range(20):
        try:
            req = urllib.request.Request(box[0], headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)}")
            fd = os.open(path, os.O_WRONLY)
            try:
                os.pwrite(fd, data, start)
            finally:
                os.close(fd)
            return len(data)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 410):  # signed URL expired
                box[0] = cdn_url(name)
            time.sleep(min(2 ** attempt, 30))
        except Exception:
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"range {start}-{end} of {name} failed")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(64 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--chunk-mb", type=int, default=16)
    a = ap.parse_args()
    with urllib.request.urlopen(HF_API, timeout=TIMEOUT) as r:
        info = json.load(r)
    files = [(s["rfilename"], s["size"], s["lfs"]["sha256"]) for s in info["siblings"]
             if s.get("lfs") and s["rfilename"].endswith(".zip")]
    for name in QUESTIONS:
        dest = os.path.join(a.out, name)
        if not os.path.exists(dest):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with urllib.request.urlopen(cdn_url(name), timeout=TIMEOUT) as r:
                data = r.read()
            with open(dest + ".part", "wb") as f:
                f.write(data)
            os.replace(dest + ".part", dest)
            print(f"[{time.strftime('%H:%M:%S')}] {name} ({len(data)} bytes; content-checked separately)", flush=True)
    pool = ThreadPoolExecutor(a.workers)
    chunk, t0, done = a.chunk_mb << 20, time.time(), 0
    for name, size, sha in sorted(files, key=lambda f: f[1]):
        dest = os.path.join(a.out, name)
        if os.path.exists(dest + ".sha256ok"):
            continue
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        part, box = dest + ".part", [cdn_url(name)]
        with open(part, "wb") as f:
            f.truncate(size)
        futs = [pool.submit(fetch_range, box, name, part, s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
        for fut in as_completed(futs):
            done += fut.result()
        got = sha256_file(part)
        if got != sha:
            os.remove(part)
            sys.exit(f"{name}: sha256 {got[:16]} != HF {sha[:16]}")
        os.replace(part, dest)
        open(dest + ".sha256ok", "w").write(sha + "\n")
        print(f"[{time.strftime('%H:%M:%S')}] {name} ok ({size / 1e9:.2f} GB, avg {done / (time.time() - t0) / 1e6:.1f} MB/s)",
              flush=True)
    open(os.path.join(a.out, ".download_complete"), "w").write("lmms-eval/VideoMMMU via ModelScope, sha256-verified\n")


if __name__ == "__main__":
    main()
