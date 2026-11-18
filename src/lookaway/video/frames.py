"""Frame sampling and extraction, cached per (frame config, video).

A frame config samples k = min(max_frames, floor(duration * fps), total) frames, k even (Qwen3-VL
merges frame pairs), at round(linspace(0, total - 1, k)), the indices Qwen3-VL's own sampler uses,
and resizes each frame to at most max_pixels pixels with both sides multiples of 32 (patch 16 x
spatial merge 2), so the served video processor keeps the frames as they are. A frame's time is
index / fps, as in the timestamps vLLM gives the model. Decoding uses the system ffmpeg/ffprobe.

Cache: $DA_VIDEO_ROOT/frames/<config tag>/<bench>/<video>.npy (uint8 [k, H, W, 3]) and .json.
"""
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .bench import VIDEO_ROOT

FACTOR = 32


@dataclass(frozen=True)
class FrameConfig:
    max_frames: int = 768
    fps: float = 2.0
    max_pixels: int = 640 * 360

    @property
    def tag(self):
        return f"f{self.max_frames}-fps{self.fps:g}-px{self.max_pixels}"

    @classmethod
    def parse(cls, tag):
        f, fps, px = tag.split("-")
        return cls(int(f[1:]), float(fps[3:]), int(px[2:]))


PRUNE_METHODS = ("evs", "vidcom2")


def parse_input(tag):
    """(FrameConfig, prune) of an input tag "<frame config tag>[+<method>-q<rate>]": prune is None or (method, rate),
    vLLM's video token pruning (video_pruning_method / video_pruning_rate) applied to the frame config's frames."""
    frames, _, spec = tag.partition("+")
    if not spec:
        return FrameConfig.parse(frames), None
    method, _, q = spec.rpartition("-q")
    if method not in PRUNE_METHODS or not 0 < float(q) < 1:
        raise ValueError(f"bad pruning spec {spec!r} (expected <{'|'.join(PRUNE_METHODS)}>-q<rate in (0, 1)>)")
    return FrameConfig.parse(frames), (method, float(q))


def sample_indices(total, fps, cfg):
    k = min(cfg.max_frames, int(total / fps * cfg.fps), total)
    k -= k % 2
    if k < 2:
        raise ValueError(f"video too short: {total} frames at {fps} fps")
    return np.linspace(0, total - 1, k).round().astype(int).tolist()


def target_size(height, width, max_pixels):
    """Qwen's smart_resize for one frame: sides rounded to multiples of 32, then scaled down to fit."""
    h, w = max(FACTOR, round(height / FACTOR) * FACTOR), max(FACTOR, round(width / FACTOR) * FACTOR)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    return h, w


def cache_paths(cfg, bench, video, root=None):
    d = Path(root or VIDEO_ROOT) / "frames" / cfg.tag / bench.partition("-")[0]
    return d / f"{video}.npy", d / f"{video}.json"


def probe(src):
    """(frames, duration_s, height, width) of the first video stream; frames are counted from the
    demuxed packets, since container frame counts are unreliable."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=nb_read_packets,width,height,duration:format=duration", "-of", "json", str(src)],
                         capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    s = info["streams"][0]
    duration = float(s.get("duration") or info["format"]["duration"])
    return int(s["nb_read_packets"]), duration, int(s["height"]), int(s["width"])


def extract(src, cfg, npy, meta_path, threads=4):
    """Decode the sampled frames of src (exact frame numbers in presentation order) with ffmpeg,
    resize them (bicubic) and write the cache; fps is the frame count over the stream duration."""
    total, duration, src_h, src_w = probe(src)
    fps = total / duration
    idx = sample_indices(total, fps, cfg)
    H, W = target_size(src_h, src_w, cfg.max_pixels)
    npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_suffix(f".{os.getpid()}.tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(idx), H, W, 3))
    select = "+".join(f"eq(n\\,{i})" for i in idx)
    cmd = ["ffmpeg", "-v", "error", "-threads", str(threads), "-i", str(src), "-an", "-sn", "-fps_mode", "passthrough",
           "-vf", f"select='{select}',scale={W}:{H}:flags=bicubic", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    frame_bytes, j = H * W * 3, 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        while j < len(idx):
            buf = p.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            out[j] = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            j += 1
        p.stdout.close()
    if j == 0:
        raise RuntimeError(f"ffmpeg decoded no frames of {src}")
    if j < len(idx):  # fewer decodable frames than packets: repeat the last one, and record it
        out[j:] = out[j - 1]
    out.flush()
    del out
    meta = {"fps": fps, "total_num_frames": total, "duration": duration, "frames_indices": idx,
            "height": H, "width": W, "src_height": src_h, "src_width": src_w, "decoded": j, "config": asdict(cfg)}
    os.replace(tmp, npy)
    meta_path.write_text(json.dumps(meta) + "\n")
    return meta


def load(cfg, bench, video, root=None):
    """(frames as a read-only memmap [k, H, W, 3], metadata) of a cached video."""
    npy, meta_path = cache_paths(cfg, bench, video, root)
    return np.load(npy, mmap_mode="r"), json.loads(meta_path.read_text())
