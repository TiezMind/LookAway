"""Opt-in prospective FSDP2 load receipts, not historical resume certification.

DA_RESUME_RECEIPTS must name a fresh run's output directory. Source files must
be immutable, trusted local checkpoints supplied to load_checkpoint: torch.load
uses weights_only=False (pickle can execute code), including NumPy/DTensor state.
Only extra_state is hashed in full; heavy shards are mmap-read sequentially,
sampling at most eight local values per tensor. No full weight/moment proof,
dataloader observation, process-group creation, or FSDP1 export is attempted.
"""
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile

_SMALL_LIMIT = 1024 * 1024
_METADATA_LIMIT = 32 * 1024 * 1024
_ENTRY_LIMIT = 100000


def _local(value):
    return value.to_local() if hasattr(value, "to_local") else value


def _sample(value):
    import torch

    value = _local(value).detach()
    count = min(8, value.numel())
    if not count:
        return torch.empty(0, dtype=value.dtype)
    # Index coordinates directly: reshape/flatten can copy an entire strided shard.
    indices = [i * (value.numel() - 1) // max(1, count - 1) for i in range(count)]
    coordinates = []
    for index in indices:
        coordinate = []
        for size in reversed(value.shape):
            coordinate.append(index % size)
            index //= size
        coordinates.append(tuple(reversed(coordinate)))
    return torch.stack([value[index] for index in coordinates]).cpu()


def _compare_state(live, source, samples=None):
    """Exact recursive small-state equality; optional bounded tensor sampling."""
    import numpy as np
    import torch

    live, source = _local(live), _local(source)
    if isinstance(live, torch.Tensor) or isinstance(source, torch.Tensor):
        if not isinstance(live, torch.Tensor) or not isinstance(source, torch.Tensor):
            return False
        if live.shape != source.shape or live.dtype != source.dtype:
            return False
        if samples is None:
            if live.numel() * live.element_size() > _SMALL_LIMIT:
                raise ValueError("exact state tensor exceeds small-state size limit")
            return torch.equal(live.detach().cpu(), source.detach().cpu())
        left, right = _sample(live), _sample(source)
        samples["tensor_count"] += 1
        samples["value_count"] += left.numel()
        deltas = [abs(a - b) for a, b in zip(left.tolist(), right.tolist())]
        difference = max(deltas, default=0.0) if all(map(math.isfinite, deltas)) else math.nan
        previous = samples["max_abs_diff"]
        samples["max_abs_diff"] = max(previous, difference) if previous is not None and math.isfinite(difference) else None
        return torch.equal(left, right) and math.isfinite(difference)
    if isinstance(live, np.ndarray) or isinstance(source, np.ndarray):
        return (isinstance(live, np.ndarray) and isinstance(source, np.ndarray)
                and live.dtype == source.dtype and live.shape == source.shape and np.array_equal(live, source))
    if isinstance(live, dict) and isinstance(source, dict):
        results = [_compare_state(live[key], source[key], samples) for key in live.keys() & source.keys()]
        return live.keys() == source.keys() and all(results)
    if type(live) is not type(source):
        return False
    if isinstance(live, (list, tuple)):
        results = [_compare_state(a, b, samples) for a, b in zip(live, source)]
        return len(live) == len(source) and all(results)
    return bool(live == source)


def _sample_report(live, source):
    report = {"sampled": True, "values_per_tensor": 8, "tensor_count": 0,
              "value_count": 0, "max_abs_diff": 0.0}
    report["equal"] = _compare_state(live, source, report)
    return report


def _load(path):
    import torch

    with zipfile.ZipFile(path) as archive:
        metadata = [entry for entry in archive.infolist() if entry.filename.endswith("/data.pkl")]
        if len(metadata) != 1 or metadata[0].file_size > _METADATA_LIMIT:
            raise ValueError("source pickle metadata size exceeds limit")
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def _optimizer(live, source):
    if set(live) != {"state", "param_groups"} or set(source) != set(live):
        raise ValueError("unsupported source optimizer schema")
    if max(len(live["state"]), len(source["state"])) > _ENTRY_LIMIT:
        raise ValueError("source optimizer entry limit exceeded")
    steps = [{key: state["step"] for key, state in item["state"].items() if "step" in state}
             for item in (live, source)]
    if not steps[1] or any(state and "step" not in state for item in (live, source) for state in item["state"].values()):
        raise ValueError("source optimizer step counters are required for nonempty states")
    values = [float(_local(value)) for value in steps[0].values()]
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("invalid optimizer step")
    equal = (live["state"].keys() == source["state"].keys() and _compare_state(*steps))
    moments = [{key: {name: value for name, value in state.items() if name != "step"}
                for key, state in item["state"].items()} for item in (live, source)]
    return {
        "optimizer_steps": {"equal": equal, "count": len(values),
                            "min": min(values, default=None), "max": max(values, default=None)},
        "optimizer_param_groups_equal": _compare_state(live["param_groups"], source["param_groups"]),
        "optimizer_sample": _sample_report(*moments),
    }


def _receipt(manager, source):
    import torch
    from torch.distributed.fsdp import FullyShardedDataParallel

    if not all((manager.should_load_model, manager.should_load_optimizer, manager.should_load_extra)):
        raise ValueError("resume receipt requires model, optimizer and extra load contents")
    if isinstance(manager.model, FullyShardedDataParallel):
        raise ValueError("FSDP1 model export is not a bounded local operation")
    if not 0 <= manager.rank < manager.world_size:
        raise ValueError("invalid source rank/world size")
    source = Path(source).resolve(strict=True)
    files = {stem: source / f"{stem}_world_size_{manager.world_size}_rank_{manager.rank}.pt"
             for stem in ("extra_state", "optim", "model")}
    for path in files.values():
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"source file escapes expected checkpoint directory: {path}")
    extra = files["extra_state"]
    if not 0 < extra.stat().st_size <= _SMALL_LIMIT:
        raise ValueError("extra state source size exceeds limit")
    report = {"phase": "post_load", "rank": manager.rank, "world_size": manager.world_size,
              "source_path": str(source), "pid": os.getpid(), "full_tensor_equality_proven": False,
              "extra_state_sha256": hashlib.sha256(extra.read_bytes()).hexdigest()}
    saved = _load(extra)
    if manager.lr_scheduler is None or not isinstance(saved.get("rng"), dict) or not saved["rng"]:
        raise ValueError("source scheduler/RNG state is required")
    report["scheduler_equal"] = _compare_state(manager.lr_scheduler.state_dict(), saved["lr_scheduler"])
    report["rng_equal"] = _compare_state(manager.get_rng_state(), saved["rng"])
    del saved
    with torch.no_grad():
        saved = _load(files["optim"])
        report.update(_optimizer(manager.optimizer.state_dict(), saved))
        del saved
        saved = _load(files["model"])
        report["model_sample"] = _sample_report(manager.model.state_dict(), saved)
        del saved
    report["verified"] = all((report["scheduler_equal"], report["rng_equal"],
                              report["optimizer_steps"]["equal"], report["optimizer_param_groups_equal"],
                              report["optimizer_sample"]["equal"], report["model_sample"]["equal"]))
    return report


def _write(path, report):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def install():
    """Call from lookaway.train.verl_ext; disabled imports do not load torch or verl."""
    if not os.environ.get("DA_RESUME_RECEIPTS"):
        return
    from verl.utils.checkpoint import fsdp_checkpoint_manager as module

    original = module.FSDPCheckpointManager.load_checkpoint
    if getattr(original, "_da_resume_receipts", False):
        return

    @functools.wraps(original)
    def load_checkpoint(self, local_path, *args, **kwargs):
        directory = os.environ.get("DA_RESUME_RECEIPTS")
        if not directory or local_path is None:
            return original(self, local_path, *args, **kwargs)
        path = Path(directory).resolve() / f"{self.rank}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        result = original(self, local_path, *args, **kwargs)
        report = _receipt(self, local_path)
        _write(path, report)
        if not report["verified"]:
            raise RuntimeError(f"resume receipt mismatch: {path}")
        module.log_with_rank(f"Resume receipt verified after load from {report['source_path']}: {path}; "
                             "model/moments sampled, full_tensor_equality_proven=false",
                             rank=self.rank, logger=module.logger)
        return result

    load_checkpoint._da_resume_receipts = True
    module.FSDPCheckpointManager.load_checkpoint = load_checkpoint
