"""vLLM engine factory and the paper's sampling parameters.

Every arm runs on one engine with one configuration (V1 model runner, piecewise CUDA graphs,
synchronous scheduling), so arms differ only in prompt, mask and controller (lookaway.harness).
"""
import os

# Paper App. D.3 (officially recommended, non-thinking).
SAMPLING = {
    "qwen": dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5),
    "gemma4": dict(temperature=1.0, top_p=0.95, top_k=64),
}
# Model cards, thinking mode for general tasks (protocols with thinking, lookaway.rules).
SAMPLING_THINKING = {
    "qwen": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),
    "gemma4": dict(temperature=1.0, top_p=0.95, top_k=64),
}
# Models whose own card settings replace their family's, {thinking: params}. Qwen3-VL-32B-Thinking's card gives one
# setting for vision-language tasks ("VL": greedy false, top_p 0.95, top_k 20, repetition_penalty 1.0,
# presence_penalty 0.0, temperature 1.0); the model has no non-thinking mode, so its no-thinking arm uses it too. Its
# generation_config.json says temperature 0.8 (top_p 0.95, top_k 20, repetition_penalty 1.0); the card wins.
_QWEN3_VL_THINKING_VL = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0,
                             repetition_penalty=1.0)
MODEL_SAMPLING = {"Qwen3-VL-32B-Thinking": {True: _QWEN3_VL_THINKING_VL, False: _QWEN3_VL_THINKING_VL}}


def sampling_for(model, family, thinking):
    """Sampling parameters of an arm: the model's own entry in MODEL_SAMPLING (by model directory name), else its
    template family's SAMPLING_THINKING / SAMPLING."""
    own = MODEL_SAMPLING.get(model)
    if own is not None:
        return dict(own[bool(thinking)])
    return dict((SAMPLING_THINKING if thinking else SAMPLING)[family])


def make_llm(model, tensor_parallel_size=1, max_model_len=None, gpu_memory_utilization=0.9,
             enable_prefix_caching=True, seed=0, da_hooks=True, language_model_only=True, **kwargs):
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ["DA_VLLM_HOOKS"] = "1" if da_hooks else "0"
    from vllm import LLM

    return LLM(
        model=model,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=enable_prefix_caching,
        async_scheduling=False,
        compilation_config={"cudagraph_mode": "PIECEWISE"},
        disable_cascade_attn=True,
        language_model_only=language_model_only,
        seed=seed,
        **kwargs,
    )
