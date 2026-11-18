"""Opt-in cleanup of video loaders and actor-local compiler pools before Ray exits."""
import functools
import json
import os
import sys


def close_compile_workers(self):
    compiler = sys.modules.get("torch._inductor.async_compile")
    if compiler is not None:
        compiler.shutdown_compile_workers()
    return {"pid": os.getpid(), "compiler_loaded": compiler is not None}


def close_after_fit(fit):
    @functools.wraps(fit)
    def wrapped(self, *args, **kwargs):
        try:
            return fit(self, *args, **kwargs)
        finally:
            training_error = sys.exc_info()[1]
            failures = []
            for name in ("train_dataloader", "val_dataloader"):
                loader = getattr(self, name, None)
                iterator = getattr(loader, "_iterator", None)
                close = getattr(iterator, "_shutdown_workers", None)
                try:
                    if close is not None:
                        close()
                    if iterator is not None:
                        loader._iterator = None
                except Exception as exc:
                    failures.append(exc)
            seen = set()
            for name in ("actor_rollout_wg", "critic_wg", "ref_policy_wg"):
                group = getattr(self, name, None)
                if group is None or id(group) in seen:
                    continue
                seen.add(id(group))
                try:
                    import ray

                    receipts = ray.get(group.video_close_compile_workers(), timeout=60)
                    print(json.dumps({"video_compile_cleanup": name, "workers": receipts}), flush=True)
                except Exception as exc:
                    failures.append(exc)
            try:
                close_compile_workers(self)
            except Exception as exc:
                failures.append(exc)
            if failures:
                if training_error is None:
                    raise RuntimeError("video worker shutdown failed") from failures[0]
                training_error.add_note(f"Video cleanup also failed: {failures!r}")

    wrapped._da_video_clean_exit = True
    return wrapped


def install():
    if os.environ.get("DA_VIDEO_CLEAN_EXIT") != "1" or os.environ.get("DA_VIDEO_TRAIN") != "1":
        return
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.single_controller.base.decorator import Dispatch, register
    from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker

    for cls in (ActorRolloutRefWorker, TrainingWorker):
        if not hasattr(cls, "video_close_compile_workers"):
            cls.video_close_compile_workers = register(
                dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)(close_compile_workers)
    if not getattr(RayPPOTrainer.fit, "_da_video_clean_exit", False):
        RayPPOTrainer.fit = close_after_fit(RayPPOTrainer.fit)


def main():
    """Explicit driver shutdown complements actor-side loader cleanup."""
    if os.environ.get("DA_VIDEO_CLEAN_EXIT") != "1" or os.environ.get("DA_VIDEO_TRAIN") != "1":
        raise ValueError("video lifecycle entry requires both video opt-ins")
    import ray
    import runpy

    try:
        runpy.run_module("verl.trainer.main_ppo", run_name="__main__")
    finally:
        training_error = sys.exc_info()[1]
        try:
            ray.shutdown()
        except Exception as exc:
            if training_error is None:
                raise
            training_error.add_note(f"Ray shutdown also failed: {exc!r}")


if __name__ == "__main__":
    main()
