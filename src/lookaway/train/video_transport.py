"""Opt-in, descriptor-only video transport; materialize at the actor prepare boundary.

Descriptors contain no tensors and name immutable video assets, ordered clips,
and the exact preprocessing configuration. Cache storage is private: returned
tensors are CPU clones, so model preparation cannot mutate later rollouts.
"""
import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping

from . import video_items

LAZY_VIDEO_KEY = "da_video_lazy"
DEFAULT_CACHE_BYTES = 1024**3
DEFAULT_CACHE_ENTRIES = 4
_MAX_DESCRIPTOR_BYTES = 65536
_PIXEL_KEYS = {"pixel_values_videos", "video_grid_thw"}
_DESCRIPTOR_KEYS = {"version", "source", "video", "clips", "frames", "processor", "identity"}
_processor_lock = threading.RLock()
_initial_frames = video_items.FRAMES


def lazy_inputs_enabled():
    return os.environ.get("DA_VIDEO_LAZY_INPUTS") == "1"


def _require_opt_in():
    for name in ("DA_VIDEO_TRAIN", "DA_VIDEO_LAZY_INPUTS"):
        if os.environ.get(name) != "1":
            raise ValueError(f"lazy video descriptor needs {name}=1")


def _json(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("video descriptor/configuration must be finite JSON data") from exc


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _class_name(value):
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _processor_identity(processor):
    import transformers

    vp = getattr(processor, "video_processor", None)
    if vp is None or not callable(getattr(vp, "to_dict", None)):
        raise ValueError("lazy video descriptor requires a serializable video processor")
    # The existing vision_inputs lock also protects eager calls sharing this processor.
    with video_items._lock:
        config = {"class": _class_name(vp), "config": vp.to_dict(),
                  "kwargs": video_items.processor_kwargs(processor), "transformers": transformers.__version__}
        return _digest(config)


def _clips(clips):
    if not isinstance(clips, (list, tuple)) or not clips:
        raise ValueError("video descriptor clips must be a nonempty ordered sequence")
    result = []
    for clip in clips:
        if (not isinstance(clip, (list, tuple)) or len(clip) != 2
                or any(type(n) is not int for n in clip)):
            raise ValueError("video descriptor clip bounds must be integer pairs")
        a, b = clip
        if a < 0 or b <= a or a % 2 or b % 2:
            raise ValueError("video descriptor clips must contain complete nonnegative frame pairs")
        result.append([a, b])
    return result


def _name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise ValueError("video descriptor source/video must be nonempty strings")
    return value


def describe(processor, source, video, clips):
    """Return one transport row, with an immutable JSON descriptor as its value."""
    _require_opt_in()
    with _processor_lock:
        payload = {"version": 1, "source": _name(source), "video": _name(video), "clips": _clips(clips),
                   "frames": video_items.FRAMES, "processor": _processor_identity(processor)}
        payload["identity"] = _digest(payload)
    encoded = _json(payload)
    if len(encoded.encode("utf-8")) > _MAX_DESCRIPTOR_BYTES:
        raise ValueError("video descriptor exceeds the transport size limit")
    return {LAZY_VIDEO_KEY: encoded}


def _parse(row):
    if set(row) != {LAZY_VIDEO_KEY}:
        raise ValueError("video descriptor cannot be mixed with eager multimodal inputs")
    encoded = row[LAZY_VIDEO_KEY]
    if not isinstance(encoded, str) or len(encoded.encode("utf-8")) > _MAX_DESCRIPTOR_BYTES:
        raise ValueError("video descriptor must be a bounded JSON string")
    try:
        payload = json.loads(encoded)
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid video descriptor JSON") from exc
    if (not isinstance(payload, dict) or set(payload) != _DESCRIPTOR_KEYS
            or type(payload["version"]) is not int or payload["version"] != 1):
        raise ValueError("unsupported video descriptor schema/version")
    _name(payload["source"])
    _name(payload["video"])
    _clips(payload["clips"])
    for key in ("processor", "identity"):
        value = payload[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"invalid video descriptor {key}")
    if not isinstance(payload["frames"], str):
        raise ValueError("invalid video descriptor frame configuration")
    identity = {key: value for key, value in payload.items() if key != "identity"}
    if payload["identity"] != _digest(identity):
        raise ValueError("video descriptor content identity mismatch")
    return payload


def _check_config(processor, payload):
    if payload["frames"] != video_items.FRAMES:
        raise ValueError("video descriptor frame configuration differs from this process")
    # video_items.video caches by source/video, not by its module-global FRAMES.
    if video_items.FRAMES != _initial_frames:
        raise ValueError("changing the frame configuration requires a fresh process")
    if payload["processor"] != _processor_identity(processor):
        raise ValueError("video descriptor processor configuration differs from this process")


def _validate_pixels(pixels, payload):
    import torch

    if not isinstance(pixels, Mapping) or set(pixels) != _PIXEL_KEYS:
        raise ValueError("video processor must return exactly pixel_values_videos and video_grid_thw")
    for value in pixels.values():
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.layout != torch.strided:
            raise ValueError("lazy video materialization requires dense CPU tensors")
    grid, values = pixels["video_grid_thw"], pixels["pixel_values_videos"]
    if (grid.dtype not in (torch.int32, torch.int64) or grid.shape != (len(payload["clips"]), 3)
            or not bool((grid > 0).all()) or values.ndim != 2 or not values.is_floating_point()
            or values.shape[0] != int(grid.prod(dim=1).sum())):
        raise ValueError("video processor returned inconsistent pixel/grid shapes")


def _clone(pixels):
    return {key: value.detach().clone() for key, value in pixels.items()}


class VideoInputCache:
    """Private tensor LRU, bounded by both bytes and count; one instance per process."""

    def __init__(self, max_bytes=DEFAULT_CACHE_BYTES, max_entries=DEFAULT_CACHE_ENTRIES):
        if type(max_bytes) is not int or type(max_entries) is not int or min(max_bytes, max_entries) < 0:
            raise ValueError("video cache limits must be nonnegative integers")
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self._reset()

    def _reset(self):
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self._entries = OrderedDict()
        self._nbytes = 0

    def _process(self):
        if self._pid != os.getpid():
            self._reset()

    @property
    def nbytes(self):
        self._process()
        with self._lock:
            return self._nbytes

    def __len__(self):
        self._process()
        with self._lock:
            return len(self._entries)

    def clear(self):
        self._process()
        with self._lock:
            self._entries.clear()
            self._nbytes = 0

    def _get(self, identity, load, grid_only):
        self._process()
        with self._lock:
            if identity in self._entries:
                pixels, _ = self._entries[identity]
                self._entries.move_to_end(identity)
            else:
                pixels = load()
                nbytes = sum(value.numel() * value.element_size() for value in pixels.values())
                if self.max_entries and nbytes <= self.max_bytes:
                    while self._entries and (len(self._entries) >= self.max_entries
                                             or self._nbytes + nbytes > self.max_bytes):
                        _, (_, removed_bytes) = self._entries.popitem(last=False)
                        self._nbytes -= removed_bytes
                    pixels = _clone(pixels)
                    self._entries[identity] = (pixels, nbytes)
                    self._nbytes += nbytes
            if grid_only:
                return {"video_grid_thw": pixels["video_grid_thw"].detach().clone()}
            return _clone(pixels)


_cache = VideoInputCache()


def _after_fork():
    global _processor_lock
    _processor_lock = threading.RLock()
    _cache._reset()
    if lazy_inputs_enabled() and os.environ.get("DA_VIDEO_TRAIN") == "1":
        video_items._lock = threading.Lock()


os.register_at_fork(after_in_child=_after_fork)


def materialize(processor, row, *, cache=None, grid_only=False):
    """Resolve one lazy row to CPU tensors, or return an eager/text row unchanged.

    Call on each already-reordered microbatch row before verl's base
    prepare_model_inputs. grid_only is reserved for worker MRoPE preparation,
    avoiding pixel clones retained across asynchronous reward requests.
    """
    if row is None:
        return row
    if not isinstance(row, Mapping):
        raise ValueError("multimodal inputs must be a dictionary or a video descriptor")
    if LAZY_VIDEO_KEY not in row:
        return row
    _require_opt_in()
    payload = _parse(row)
    cache = _cache if cache is None else cache
    with _processor_lock:
        _check_config(processor, payload)

        def load():
            pixels = video_items.vision_inputs(processor, payload["source"], payload["video"], payload["clips"])
            _check_config(processor, payload)
            _validate_pixels(pixels, payload)
            return pixels

        return cache._get(payload["identity"], load, grid_only)
