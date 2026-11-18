"""Derive a sparser frame cache from an existing one, without decoding the videos again.

For each video, the target config's sample indices (frames.sample_indices: k = min(max_frames, floor(duration * fps),
total), even, at round(linspace(0, total - 1, k))) are mapped to the nearest frame the source cache holds (a repeat
moves to the next free one, so the frames stay distinct and in order), and those frames are copied. The metadata's frames_indices are the source frame numbers actually used, so the timestamps the
model reads are the copied frames' true times; `nn_error_s` records the largest distance from a target index. Same
resolution as the source (the max_pixels of both tags must match). Output: <root>/frames/<dst tag>/<bench>/<video>
.{npy,json} and SHA256SUMS over the .npy files, deterministic for a given source cache.

  python scripts/video/derive_frames.py --src f768-fps2-px230400 --dst f192-fps2-px230400 --bench videoholmes \
      --split test [--root /tmp/da_video] [--push <dir>]
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from lookaway.video import bench as B  # noqa: E402
from lookaway.video import frames as F  # noqa: E402


def derive(src_cfg, dst_cfg, bench, video, root):
    s_npy, s_meta = F.cache_paths(src_cfg, bench, video, root)
    d_npy, d_meta = F.cache_paths(dst_cfg, bench, video, root)
    meta = json.loads(s_meta.read_text())
    have = np.asarray(meta["frames_indices"])
    want = np.asarray(F.sample_indices(meta["total_num_frames"], meta["fps"], dst_cfg))
    if len(want) > len(have):
        raise ValueError(f"{video}: target needs {len(want)} frames, source holds {len(have)}")
    right = np.clip(np.searchsorted(have, want), 1, len(have) - 1)
    pos = np.where(want - have[right - 1] <= have[right] - want, right - 1, right)
    # Nearest neighbours can coincide when the two grids have similar spacing (both are rounded linspaces): keep the
    # positions strictly increasing by moving a repeat to the next free source frame.
    for i in range(len(pos)):
        pos[i] = min(max(pos[i], pos[i - 1] + 1 if i else 0), len(have) - (len(pos) - i))
    frames = np.load(s_npy, mmap_mode="r")
    d_npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = d_npy.with_suffix(".tmp.npy")
    np.save(tmp, np.ascontiguousarray(frames[pos]))
    tmp.replace(d_npy)
    out = {**meta, "frames_indices": have[pos].tolist(), "config": {"max_frames": dst_cfg.max_frames, "fps": dst_cfg.fps,
                                                                    "max_pixels": dst_cfg.max_pixels},
           "decoded": int(np.sum(pos < meta["decoded"])), "derived_from": src_cfg.tag,
           "source_positions": pos.tolist(), "nn_error_s": float(np.max(np.abs(have[pos] - want)) / meta["fps"])}
    d_meta.write_text(json.dumps(out) + "\n")
    return len(pos), out["nn_error_s"]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", type=Path, default=B.VIDEO_ROOT)
    ap.add_argument("--push", type=Path, help="copy the derived bench directory (npy, json, SHA256SUMS) here")
    a = ap.parse_args()
    src_cfg, dst_cfg = F.FrameConfig.parse(a.src), F.FrameConfig.parse(a.dst)
    if src_cfg.max_pixels != dst_cfg.max_pixels or dst_cfg.max_frames > src_cfg.max_frames:
        raise SystemExit("the target must keep the resolution and hold at most as many frames as the source")
    videos = sorted({it.video for it in B.split(a.bench, a.split)})
    errs, counts = [], []
    for v in videos:
        k, e = derive(src_cfg, dst_cfg, a.bench, v, a.root)
        counts.append(k)
        errs.append(e)
    d = a.root / "frames" / dst_cfg.tag / a.bench
    lines = [f"{sha256(d / f'{v}.npy')}  {v}.npy" for v in videos]
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(json.dumps({"bench": a.bench, "split": a.split, "videos": len(videos), "frames_median": float(np.median(counts)),
                      "frames_max": int(max(counts)), "nn_error_s_max": max(errs),
                      "sha256sums": sha256(d / "SHA256SUMS")}), flush=True)
    if a.push:
        dst = a.push / dst_cfg.tag / a.bench
        dst.mkdir(parents=True, exist_ok=True)
        for v in videos:
            for ext in (".npy", ".json"):
                shutil.copyfile(d / f"{v}{ext}", dst / f"{v}{ext}")
        shutil.copyfile(d / "SHA256SUMS", dst / "SHA256SUMS")
        bad = [v for v in videos if sha256(dst / f"{v}.npy") != sha256(d / f"{v}.npy")]
        if bad:
            raise SystemExit(f"pushed copies differ: {bad[:3]}")
        print(f"pushed to {dst}", flush=True)


if __name__ == "__main__":
    main()
