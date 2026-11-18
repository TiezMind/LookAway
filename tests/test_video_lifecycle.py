import importlib
from types import SimpleNamespace

import pytest


@pytest.fixture
def lifecycle():
    assert importlib.util.find_spec("lookaway.train.video_lifecycle"), "video lifecycle helper missing"
    return importlib.import_module("lookaway.train.video_lifecycle")


def test_fit_cleanup_runs_after_training_return_and_preserves_value(lifecycle):
    events = []
    iterator = SimpleNamespace(_shutdown_workers=lambda: events.append("closed"))
    trainer = SimpleNamespace(train_dataloader=SimpleNamespace(_iterator=iterator),
                              val_dataloader=SimpleNamespace(_iterator=None))

    def fit(self, value):
        assert self.train_dataloader._iterator is iterator
        events.append("trained")
        return value

    assert lifecycle.close_after_fit(fit)(trainer, 42) == 42
    assert events == ["trained", "closed"]
    assert trainer.train_dataloader._iterator is None


def test_fit_cleanup_preserves_training_exception(lifecycle):
    closed = []
    trainer = SimpleNamespace(train_dataloader=SimpleNamespace(
        _iterator=SimpleNamespace(_shutdown_workers=lambda: closed.append(True))))

    def fit(self):
        raise RuntimeError("training failed")

    with pytest.raises(RuntimeError, match="training failed"):
        lifecycle.close_after_fit(fit)(trainer)
    assert closed == [True]


def test_real_partial_stateful_loader_children_are_joined(lifecycle):
    from torchdata.stateful_dataloader import StatefulDataLoader

    loader = StatefulDataLoader(list(range(100)), batch_size=4, num_workers=2)
    trainer = SimpleNamespace(train_dataloader=loader)
    workers = []

    def fit(self):
        iterator = iter(self.train_dataloader)
        assert next(iterator).tolist() == [0, 1, 2, 3]
        workers.extend(iterator._workers)
        assert all(worker.is_alive() for worker in workers)
        return self.train_dataloader.state_dict()

    state = lifecycle.close_after_fit(fit)(trainer)
    assert state["_snapshot"]["_snapshot_step"] == 1
    assert not any(worker.is_alive() for worker in workers)
    assert loader._iterator is None


def test_fit_closes_each_distinct_training_worker_group_after_return(lifecycle, monkeypatch):
    import sys
    events = []
    actor = SimpleNamespace(video_close_compile_workers=lambda: events.append("actor") or ["actor-ref"])
    critic = SimpleNamespace(video_close_compile_workers=lambda: events.append("critic") or ["critic-ref"])
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs, timeout: []))
    trainer = SimpleNamespace(actor_rollout_wg=actor, ref_policy_wg=actor, critic_wg=critic)

    def fit(self):
        events.append("fit")
        return 42

    assert lifecycle.close_after_fit(fit)(trainer) == 42
    assert events == ["fit", "actor", "critic"]


def test_cleanup_rpc_timeout_preserves_training_error_and_continues(lifecycle, monkeypatch):
    import sys

    calls = []
    def get(refs, *, timeout):
        calls.append((refs, timeout))
        if refs == ["blocked"]:
            raise TimeoutError("worker did not return")
        return [{"pid": 2, "compiler_loaded": True}]

    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=get))
    trainer = SimpleNamespace(
        actor_rollout_wg=SimpleNamespace(video_close_compile_workers=lambda: ["blocked"]),
        critic_wg=SimpleNamespace(video_close_compile_workers=lambda: ["ready"]))
    error = RuntimeError("original failure")

    def fit(self):
        raise error

    with pytest.raises(RuntimeError, match="original failure") as caught:
        lifecycle.close_after_fit(fit)(trainer)
    assert caught.value is error
    assert calls == [(["blocked"], 60), (["ready"], 60)]
    assert "worker did not return" in " ".join(error.__notes__)


def test_worker_pool_cleanup_calls_only_already_imported_compiler(lifecycle, monkeypatch):
    import sys
    events = []
    module = SimpleNamespace(shutdown_compile_workers=lambda: events.append("closed"))
    monkeypatch.setitem(sys.modules, "torch._inductor.async_compile", module)
    report = lifecycle.close_compile_workers(None)
    assert report["compiler_loaded"] and report["pid"] > 0
    assert events == ["closed"]
    monkeypatch.delitem(sys.modules, "torch._inductor.async_compile")
    assert not lifecycle.close_compile_workers(None)["compiler_loaded"]
    assert "torch._inductor.async_compile" not in sys.modules


def test_worker_cleanup_failure_does_not_hide_training_failure(lifecycle):
    def close():
        raise RuntimeError("compile cleanup failed")

    error = RuntimeError("training failure")
    trainer = SimpleNamespace(actor_rollout_wg=SimpleNamespace(video_close_compile_workers=close))

    def fit(self):
        raise error

    with pytest.raises(RuntimeError, match="training failure") as caught:
        lifecycle.close_after_fit(fit)(trainer)
    assert caught.value is error
    assert "compile cleanup failed" in " ".join(error.__notes__)


def test_install_is_video_opt_in_and_idempotent(lifecycle, monkeypatch):
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker
    from verl.single_controller.base.decorator import MAGIC_ATTR, Dispatch

    original = RayPPOTrainer.fit
    monkeypatch.setattr(RayPPOTrainer, "fit", original)
    for cls in (ActorRolloutRefWorker, TrainingWorker):
        monkeypatch.delattr(cls, "video_close_compile_workers", raising=False)
    monkeypatch.delenv("DA_VIDEO_CLEAN_EXIT", raising=False)
    lifecycle.install()
    assert RayPPOTrainer.fit is original
    monkeypatch.setenv("DA_VIDEO_CLEAN_EXIT", "1")
    monkeypatch.delenv("DA_VIDEO_TRAIN", raising=False)
    lifecycle.install()
    assert RayPPOTrainer.fit is original
    monkeypatch.setenv("DA_VIDEO_TRAIN", "1")
    lifecycle.install()
    wrapped = RayPPOTrainer.fit
    assert wrapped is not original
    for cls in (ActorRolloutRefWorker, TrainingWorker):
        assert getattr(cls.video_close_compile_workers, MAGIC_ATTR)["dispatch_mode"] == Dispatch.ONE_TO_ALL
        assert getattr(cls.video_close_compile_workers, MAGIC_ATTR)["blocking"] is False
    lifecycle.install()
    assert RayPPOTrainer.fit is wrapped


def test_clean_exit_entry_is_only_used_for_explicit_video_opt_in(monkeypatch):
    from lookaway.train import rl

    monkeypatch.delenv("DA_VIDEO_CLEAN_EXIT", raising=False)
    assert rl.ppo_entry({"modality": "video"}) == "verl.trainer.main_ppo"
    monkeypatch.setenv("DA_VIDEO_CLEAN_EXIT", "1")
    assert rl.ppo_entry({"modality": "video"}) == "lookaway.train.video_lifecycle"
    assert rl.ppo_entry({}) == "verl.trainer.main_ppo"


@pytest.mark.parametrize("training_fails", [False, True])
def test_driver_cleanup_does_not_hide_training_error(lifecycle, monkeypatch, training_fails):
    import runpy
    import sys

    training_error = RuntimeError("original training failure")

    def train(*args, **kwargs):
        if training_fails:
            raise training_error

    def shutdown():
        raise OSError("cleanup failure")

    monkeypatch.setenv("DA_VIDEO_CLEAN_EXIT", "1")
    monkeypatch.setenv("DA_VIDEO_TRAIN", "1")
    monkeypatch.setattr(runpy, "run_module", train)
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(shutdown=shutdown))
    if training_fails:
        with pytest.raises(RuntimeError, match="original training failure") as exc:
            lifecycle.main()
        assert exc.value is training_error
        assert "cleanup failure" in " ".join(exc.value.__notes__)
    else:
        with pytest.raises(OSError, match="cleanup failure"):
            lifecycle.main()
