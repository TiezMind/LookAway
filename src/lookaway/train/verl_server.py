"""verl rollout server for DA: vLLMHttpServer with the harness's rules for masked generation.

- Engine settings the plugin requires (lookaway.engine.make_llm) are forced, the DA hooks enabled and
  the plugin's events logged per server under $DA_TRAIN_ROLLOUT_LOGS.
- Admission (lookaway.harness.Admission): a request enters the engine only while the KV blocks reserved
  for every admitted request at its full length fit the pool, so the scheduler never preempts
  (preemption re-prefills generated tokens without the DA mask).
- Requests with the same prompt prefill it once: the first runs a one-token warm-up and the rest
  start from the prefix cache.
- A masked request the plugin reports as recomputed unmasked, or that vLLM preempted, is
  generated again; its output carries the plugin's own totals (request_done) for the agent loop
  to check against the replay.
"""
import asyncio
import hashlib
import itertools
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import ray

from lookaway.harness import Admission, Events, check_import_root, external_id
from verl.workers.rollout.vllm_rollout import ServerAdapter
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer, vLLMReplica

REQUIRED_ENGINE_ARGS = {"async_scheduling": False, "disable_cascade_attn": True, "language_model_only": True}
LOGITS_PROCESSOR = "lookaway.controller:ControllerLogitsProcessor"
MAX_ATTEMPTS = 3
FLUSH_AFTER_S = 0.5
WEIGHT_SOCKET = "ipc:///tmp/rl-colocate-zmq-"


def socket_scope():
    """Names a run's colocated weight-transfer sockets (WEIGHT_SOCKET<scope>-replica-...). verl uses
    the Ray job id, but every local Ray cluster numbers its jobs from 1, so two runs on one node would
    unlink and bind each other's sockets; the Ray session tells their clusters apart."""
    ctx = ray.get_runtime_context()
    return f"{ctx.get_job_id()}-{hashlib.sha1(ctx.get_session_name().encode()).hexdigest()[:10]}"


def request_record(res):
    """What vLLM's final RequestOutput tells of a request beyond verl's TokenOutput (which keeps
    only stop_reason "completed"/"aborted"): finish reason, the stop string or token matched,
    preemptions, cached prompt tokens and the engine's timing stats."""
    o = res.outputs[0] if res.outputs else None
    metrics = getattr(res, "metrics", None)
    if metrics is not None and not hasattr(metrics, "__dict__"):
        metrics = SimpleNamespace(**{k: getattr(metrics, k) for k in getattr(metrics, "__slots__", ())})
    return {"finished": res.finished, "num_cached_tokens": getattr(res, "num_cached_tokens", None),
            "finish_reason": None if o is None else o.finish_reason,
            "vllm_stop_reason": None if o is None else o.stop_reason,
            "num_preempted": None if o is None else getattr(o, "num_preempted", None),
            "num_output": None if o is None else len(o.token_ids),
            "metrics": None if metrics is None else {k: v for k, v in vars(metrics).items()
                                                     if isinstance(v, (int, float, str, bool, type(None)))}}


def record_requests(engine, final):
    """Wraps engine.generate to put each finished request's request_record in final[request id];
    video UUIDs and expansion checks are keyed by request, never installed per coroutine."""
    generate = engine.generate
    engine._da_video_requests = {}

    async def recorded(*args, request_id, **kwargs):
        video = engine._da_video_requests.get(request_id)
        if video is not None:
            kwargs["prompt"] = {**kwargs["prompt"], "multi_modal_uuids": video["uuids"]}
        last = None
        async for last in generate(*args, request_id=request_id, **kwargs):
            yield last
        if video is not None:
            got = getattr(last, "prompt_token_ids", None)
            if got is None or list(got) != video["expected"]:
                raise RuntimeError(f"{request_id}: served prompt differs from the expected video expansion "
                                   f"({None if got is None else len(got)} vs {len(video['expected'])} tokens)")
        if last is not None:
            final[request_id] = request_record(last)

    engine.generate = recorded


class DAServerAdapter(ServerAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        job = f"{WEIGHT_SOCKET}{ray.get_runtime_context().get_job_id()}-"
        if not self.zmq_handle.startswith(job):
            raise RuntimeError(f"verl's weight socket {self.zmq_handle} does not start with {job}")
        self.zmq_handle = f"{WEIGHT_SOCKET}{socket_scope()}-{self.zmq_handle[len(job):]}"


class DAvLLMHttpServer(vLLMHttpServer):
    def _preprocess_engine_kwargs(self, engine_kwargs):
        super()._preprocess_engine_kwargs(engine_kwargs)
        required = dict(REQUIRED_ENGINE_ARGS)
        if os.environ.get("DA_VIDEO_TRAIN") == "1":
            from lookaway.video.frames import FrameConfig
            from lookaway.video.harness import engine_kwargs as video_engine_kwargs

            from .video_items import processor_kwargs

            video = video_engine_kwargs(FrameConfig())
            video.pop("max_model_len")  # RL owns context sizing, not the evaluation harness.
            video["mm_processor_kwargs"] = processor_kwargs(self.model_config.processor)
            required.update(video)
            engine_kwargs["max_model_len"] = self.config.max_model_len
        for k, v in required.items():
            if engine_kwargs.get(k, v) != v:
                raise ValueError(f"the DA plugin needs {k}={v}, the config sets {engine_kwargs[k]}")
            engine_kwargs[k] = v
        self._da_processor_kwargs = engine_kwargs.get("mm_processor_kwargs", {})
        compilation = engine_kwargs.get("compilation_config") or {}
        if isinstance(compilation, str):
            compilation = json.loads(compilation)
        if compilation.get("cudagraph_mode", "PIECEWISE") not in ("PIECEWISE", "NONE"):
            raise ValueError(f"the DA plugin needs PIECEWISE or NONE CUDA graphs, not {compilation['cudagraph_mode']}")
        engine_kwargs["compilation_config"] = {**compilation, "cudagraph_mode": compilation.get("cudagraph_mode", "PIECEWISE")}
        engine_kwargs["logits_processors"] = sorted({*(engine_kwargs.get("logits_processors") or []), LOGITS_PROCESSOR})
        if engine_kwargs.get("speculative_config") or (self.config.mtp is not None and self.config.mtp.enable):
            raise ValueError("the DA plugin does not support speculative decoding")

    async def launch_server(self, *args, **kwargs):
        if self.nnodes != 1:
            raise NotImplementedError("DA rollout servers run on one node")
        root = Path(os.environ.get("DA_TRAIN_ROLLOUT_LOGS", "/tmp/da_train/rollout_logs"))
        self.da_log_dir = root / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-r{self.replica_rank}"
        os.environ["DA_VLLM_LOG_DIR"] = str(self.da_log_dir)
        os.environ["DA_VLLM_HOOKS"] = "1"
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        os.environ["VERL_RAY_JOB_ID"] = socket_scope()  # the engine's workers name their sockets with it
        await super().launch_server(*args, **kwargs)
        self._events = Events(self.da_log_dir)
        self._events.poll()
        kv = self._events.last("kv_cache")  # the first kv_cache event is vLLM's profiling pool
        check_import_root(kv)
        cfg = self.engine.vllm_config
        if kv["num_blocks"] != cfg.cache_config.num_gpu_blocks:
            raise RuntimeError(f"plugin saw {kv['num_blocks']} KV blocks, the scheduler {cfg.cache_config.num_gpu_blocks}")
        self.kernel_block = None  # the plugin logs it (init event) at the engine's first step
        self._admission = Admission(kv, self.config.response_length, cfg.scheduler_config.max_num_seqs,
                                    cfg.model_config.max_model_len)
        self._admit = asyncio.Condition()
        self._warm = {}  # prompt digest -> task prefilling it
        self._ids = itertools.count()
        self._flushing = None
        self._masked, self._done, self._recomputed = set(), {}, set()  # request ids
        self._final = {}  # request id -> what vLLM's last RequestOutput says of it
        record_requests(self.engine, self._final)

    def da_info(self):
        return {"log_dir": str(self.da_log_dir), "kernel_block": self.kernel_block,
                "admission_budget": self._admission.budget, "kv_blocks": self._admission.kv["num_blocks"]}

    def _poll(self):
        new = self._events.poll()
        self._events.records.clear()  # a training run logs millions of events; only new ones matter here
        for e in new:
            rid = external_id(e.get("req_id", ""))
            if e["event"] == "request_done" and rid in self._masked:
                self._done[rid] = e
            elif e["event"] == "recompute_unmasked":
                self._recomputed.add(rid)
            elif e["event"] == "init":
                self.kernel_block = int(next(iter(e["kernel_block_sizes"].values())))

    async def _await_init(self):
        t0 = time.monotonic()
        while self.kernel_block is None:
            self._poll()
            if time.monotonic() - t0 > 60:
                raise RuntimeError(f"no init event from the DA plugin in {self.da_log_dir}")
            await asyncio.sleep(0.02)

    async def _admitted(self, blocks):
        async with self._admit:
            await self._admit.wait_for(lambda: self._admission.fits(blocks))
            self._admission.admit(blocks)

    async def _release(self, blocks):
        async with self._admit:
            self._admission.release(blocks)
            self._admit.notify_all()

    async def _run(self, prompt_ids, sampling_params, request_id, expected_prompt_ids=None,
                   multi_modal_uuids=None, **kwargs):
        length = len(prompt_ids) if expected_prompt_ids is None else len(expected_prompt_ids)
        blocks = self._admission.reserve(length, sampling_params.get("max_tokens"))
        await self._admitted(blocks)
        try:
            if expected_prompt_ids is not None:
                self.engine._da_video_requests[request_id] = {"expected": list(expected_prompt_ids),
                                                              "uuids": multi_modal_uuids}
            out = await vLLMHttpServer.generate(self, prompt_ids, dict(sampling_params), request_id, **kwargs)
        except BaseException:
            self._final.pop(request_id, None)
            raise
        finally:
            self.engine._da_video_requests.pop(request_id, None)
            await self._release(blocks)
        out.extra_fields["da_request"] = {**(self._final.pop(request_id, None) or {}),
                                          "recomputed_unmasked": request_id in self._recomputed}
        return out

    async def _prefill(self, prompt_ids, request_id, **kwargs):
        """Caches the prompt's KV (the prefill is unmasked, so any arm may reuse it)."""
        out = await self._run(prompt_ids, {"max_tokens": 1}, f"{request_id}.warm", **kwargs)
        if out.stop_reason == "aborted":
            raise RuntimeError(f"{request_id}: prompt warmup aborted")

    async def generate(self, prompt_ids, sampling_params, request_id, **kwargs):
        da = (sampling_params.get("extra_args") or {}).get("da")
        if da is None:
            raise ValueError("DA rollout servers serve DA requests only (extra_args.da)")
        digest = hashlib.sha1(np.asarray(prompt_ids, dtype=np.int64).tobytes())
        if kwargs.get("video_data") is None and any(
                kwargs.get(key) is not None for key in ("expected_prompt_ids", "multi_modal_uuids")):
            raise ValueError("video expansion metadata requires video_data")
        if kwargs.get("video_data") is not None:
            if os.environ.get("DA_VIDEO_TRAIN") != "1":
                raise ValueError("video rollouts require DA_VIDEO_TRAIN=1")
            expected = kwargs.get("expected_prompt_ids")
            if expected is None:
                raise ValueError("video rollouts require expected_prompt_ids")
            uuids = kwargs.get("multi_modal_uuids") or {}
            if (len(uuids.get("video", [])) != len(kwargs["video_data"])
                    or not uuids.get("video") or not all(isinstance(u, str) and u for u in uuids["video"])):
                raise ValueError("video rollouts require one nonempty UUID per clip")
            if len(expected) != da["layout"]["prompt_len"]:
                raise ValueError("expanded prompt length differs from the DA layout")
            max_tokens = sampling_params.get("max_tokens",
                                             sampling_params.get("max_new_tokens", self.config.response_length))
            if len(expected) > self.config.prompt_length or len(expected) + max_tokens > self.config.max_model_len:
                raise ValueError("expanded prompt leaves insufficient room for the full response guard budget")
            sampling_params = {**sampling_params, "max_tokens": max_tokens}
            sampling_params.pop("max_new_tokens", None)
            digest.update(np.asarray(expected, dtype=np.int64).tobytes())
            digest.update(json.dumps({"uuids": uuids, "processor": getattr(self, "_da_processor_kwargs", {}),
                                      "request_processor": kwargs.get("mm_processor_kwargs", {})},
                                     sort_keys=True).encode())
        digest = digest.hexdigest()
        warm = self._warm.get(digest)
        if warm is None:
            warm_id = f"{request_id}.{next(self._ids)}"
            warm = self._warm[digest] = asyncio.ensure_future(self._prefill(prompt_ids, warm_id, **kwargs))
        try:
            await asyncio.shield(warm)
        except BaseException:
            if warm.done() and self._warm.get(digest) is warm:
                self._warm.pop(digest, None)
            raise
        await self._await_init()
        masked = bool(da.get("mask"))
        for attempt in range(MAX_ATTEMPTS):
            rid = f"{request_id}.{next(self._ids)}"
            if masked:
                self._masked.add(rid)
            try:
                out = await self._run(prompt_ids, sampling_params, rid, **kwargs)
            except BaseException:
                self._masked.discard(rid)
                self._done.pop(rid, None)
                self._recomputed.discard(rid)
                raise
            if not masked or out.stop_reason == "aborted":
                self._masked.discard(rid)
                self._done.pop(rid, None)
                self._recomputed.discard(rid)
                break
            self._poll()
            if rid not in self._recomputed and not out.num_preempted:
                break
            self._masked.discard(rid)
            self._done.pop(rid, None)
            self._recomputed.discard(rid)
        else:
            raise RuntimeError(f"request {request_id} was recomputed unmasked in {MAX_ATTEMPTS} attempts")
        totals = None
        if masked and out.stop_reason != "aborted":
            flush_ids = (self.model_config.tokenizer.encode("flush", add_special_tokens=False)
                         if kwargs.get("video_data") is not None else prompt_ids)
            totals = await self._totals(rid, flush_ids)
        out.extra_fields.update({"da_kernel_block": self.kernel_block, "da_attempts": attempt + 1, "da_plugin": totals})
        return out

    async def _totals(self, rid, prompt_ids):
        """The plugin's request_done record, logged once the engine steps past the request; an idle
        engine is stepped by a one-token flush request."""
        t0 = time.monotonic()
        while True:
            self._poll()
            if rid in self._done:
                e = self._done.pop(rid)
                self._masked.discard(rid)
                return {k: e[k] for k in ("attended", "attended_blocks", "steps")}
            if time.monotonic() - t0 > FLUSH_AFTER_S and (self._flushing is None or self._flushing.done()):
                self._flushing = asyncio.ensure_future(
                    self._run(prompt_ids[:8], {"max_tokens": 1}, f"flush.{next(self._ids)}"))
            if time.monotonic() - t0 > 120:
                raise RuntimeError(f"no request_done event for {rid} in {self.da_log_dir}")
            await asyncio.sleep(0.02)

    async def sleep(self):
        self._warm.clear()
        self._recomputed.clear()
        await super().sleep()

    async def wake_up(self, *args, **kwargs):
        self._warm.clear()
        await super().wake_up(*args, **kwargs)


class DAvLLMReplica(vLLMReplica):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(DAvLLMHttpServer)
