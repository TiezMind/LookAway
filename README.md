# LookAway

Code for **Do VLMs Need to Keep Looking at Long Videos While They Reason? Write It Down, Then Look Away**.

Vision-language models reason about long videos for hundreds to thousands of tokens, and every decoding step
re-reads the key–value (KV) cache of the entire video. With **LookAway** the model first writes timestamped notes on
what the question needs in a tool call (`put_away_video(notes)`), then puts the video away: the inference engine hides
the video's KV cache for the rest of the response. Varying when the video is withdrawn and what the model has written
by then shows that visual access is front-loaded; training the model to look briefly (self-distilled SFT and RL that
rewards correct answers and charges for KV reads) keeps full-video accuracy on held-out benchmarks while reading a
fraction of the KV positions.

This repository contains:

- **the engine**: a vLLM plugin (`lookaway.vllm_plugin`) that runs a policy's state machine at every decode step and
  restricts the full-attention layers to the KV blocks the policy leaves visible (here: the video clips until the
  notes call completes), with an offline replay of the same rule (`lookaway.accounting`) checked against the
  plugin for every response;
- **the video harness** (`lookaway.video`): benchmarks and seeded splits (Video-Holmes, VideoMMMU, LVBench;
  LLaVA-Video-178K for training), frame sampling and caching, clip prompts with their exact token expansion,
  generation, multiple-choice scoring and summaries;
- **policies** (`policies/`): full-video thinking, LookAway (with and without thinking; notes, pins, swaps),
  Withdraw@start / @K / @τ, Budget@N (s1 budget forcing), the E2/E4/E5 controls, and the Qwen3-VL variants;
- **training** (`lookaway.train`): teacher traces to matched SFT data, SFT with the inference-time masks, and GRPO
  with a per-token KV-read cost on [verl](https://github.com/volcengine/verl), with video inputs computed exactly
  as vLLM sees them;
- **mechanism analyses** (`lookaway.mech`): teacher-forced re-scoring with exact attention over the masked
  checkpoint (decode-time reads, knockouts, state replacement);
- the **recipes** of the paper's training runs, the training question list, the pinned positions and notes of the
  controls, and the scripts that compute the paper's numbers.

## Layout

```
src/lookaway/              engine, policy API, harness core, cost model, statistics
src/lookaway/video/        benchmarks, frames, video prompts, video harness
src/lookaway/train/        SFT and RL on verl (mask, replay, rollout server, reward), video items, traces, RL data
src/lookaway/mech/         mechanism analyses
policies/                  the arms of the paper (see "Policies") and their pinned data files
recipes/                   SFT and RL settings of the two training arms
data/video/                the frozen training question list (partitions sft / rl / val)
scripts/                   data download, experiments, held-out evaluation, reports, checkpoint preparation
tests/                     CPU unit tests
```

## Installation

Python 3.12 on Linux x86_64 with CUDA 12.9 builds (vLLM 0.29.0, torch 2.13.0) and a system `ffmpeg`/`ffprobe`
(frame extraction). The code runs from the checkout, so install it in editable mode:

```bash
uv sync                               # evaluation environment (.venv): vLLM + the plugin
uv sync --project envs/train          # training environment (envs/train/.venv): verl (pinned commit) + the plugin
uv run --project envs/train pytest -q # CPU unit tests (the training environment has every dependency)
```

`envs/eval-packages.txt` and `envs/train-packages.txt` list the exact package versions of the paper's runs. Tests
that tokenize read `models/Qwen3.6-27B` and `models/Qwen3-VL-32B-Thinking` (the tokenizer files suffice) and skip
without them. The engine tests of the mask, accounting and replay machinery drive a text policy with focus / local /
global modes, the Declarative Attention reproduction's (`tests/fixtures/policies/da_v2.py`).

## Models and data

```bash
scripts/download_models.sh Qwen/Qwen3.6-27B                 # -> models/Qwen3.6-27B (hybrid Gated DeltaNet)
scripts/download_models.sh Qwen/Qwen3-VL-32B-Thinking       # second model (pure attention), zero-shot only
scripts/download_models.sh google/siglip2-so400m-patch14-384  # SigLIP swap control
scripts/download_video_data.sh                              # annotations and videos -> $DA_VIDEO_ROOT (/tmp/da_video)
```

VideoMMMU is gated on the Hugging Face Hub; the script fetches it from the ModelScope mirror and keeps only files whose
sha256 equals the Hub's. Splits are seeded and by video (`lookaway.video.bench.split`): Video-Holmes `gate`
(661 questions) / `test` (1,837) / `trainrest` (training), VideoMMMU `gate` (200) / `rest` (400), LVBench `dev` /
`test` (1,095). Frames are sampled at 2 fps, at most 768 per video and 230,400 pixels per frame
(`f768-fps2-px230400`), and cached once per video:

```bash
python -m lookaway.video.harness frames --bench videoholmes --workers 64       # every video of the benchmark
python scripts/video/derive_frames.py --src f768-fps2-px230400 --dst f192-fps2-px230400 --bench videoholmes --split test
```

## Policies

| Arm | Paper row |
|---|---|
| `policies/video_vanilla_think.py` (`#think=0`: no thinking) | full-video thinking (no thinking) |
| `policies/video_notes_tool_think.py` | LookAway; `#keep=1` notes + pins; `#blind=1` Withdraw@start |
| `policies/video_notes_tool_nothink.py` | LookAway without thinking |
| `policies/video_withdraw_think.py#match=1`, `#at=K` | Withdraw@τ (at each question's LookAway position), Withdraw@K |
| `policies/video_budget_think.py#budget=N` | Budget@N (s1 budget forcing of the thinking) |
| `policies/video_notes_visible_think.py` | notes with the video kept visible (E1) |
| `policies/video_textonly_notes_think.py#src=own\|empty` | notes without the video in the prompt (E2) |
| `policies/video_forced_notes_think.py#src=own\|swap\|shuffle` | forced own / another question's / shuffled notes (E5) |
| `policies/video_*_qvl.py` | the Qwen3-VL-32B-Thinking variants (hermes tool calls) |
| `swap:random:` / `swap:siglip:` prefix | evaluation controls: show random / SigLIP-top clips instead of the pinned ones |

Policies that build on another policy, and the positions and notes files the controls read, are pinned by sha256;
an arm's outputs are keyed by its policy file's hash. The released policy files differ from the copies the paper's runs used only in
package names and comments, so their arm ids differ from those the pinned data files cite as sources (e.g.
`video-notes-tool-think@3b9051671d`, the paper's LookAway runs).

## Zero-shot experiments

```bash
bash scripts/experiments.sh gate         # access table on the gate splits, then decide_gate / decide_efficiency
bash scripts/experiments.sh e1           # position-matched withdrawal: notes vs Withdraw@tau, fixed 512, notes kept visible
bash scripts/experiments.sh e2           # notes without the video
bash scripts/experiments.sh e45          # forced notes (own / swap / shuffle) and pins
bash scripts/experiments.sh withdraw_k   # Withdraw@64/128/256
bash scripts/experiments.sh budget       # Budget@256/512/1024
bash scripts/experiments.sh nothink      # LookAway without thinking
bash scripts/experiments.sh qvl          # Qwen3-VL-32B-Thinking
```

Every command takes harness arguments after the experiment name, e.g. `--shard 0/4` to split the videos over four GPU
pairs (`CUDA_VISIBLE_DEVICES`). Outputs go to `outputs/video/<model>/<bench>-<split>/<frames>/<arm id>/s<seed>/`;
`python -m lookaway.video.harness verify --model Qwen3.6-27B` re-checks the plugin accounting of every record.
Decode time is the roofline model of Declarative Attention (one B200, bf16, MFU 0.40, MBU 0.70;
`lookaway.roofline`) from the decode steps and KV reads the plugin measures; statistics resample videos.

## Training

```bash
source envs/train/.venv/bin/activate
NOTES=policies/video_notes_tool_think.py; VANILLA=policies/video_vanilla_think.py; ITEMS=data/video/train_items.jsonl

# 1. teacher traces: the base model on the training questions (LLaVA-Video 2-3 min academic, Video-Holmes trainrest),
#    both arms, two seeds (protocol t2: thinking, 32K-token cap; RL rollouts use t2s, the 8,192-token cap)
for spec in llavavideo:train videoholmes:trainrest; do
  python -m lookaway.video.harness generate --model models/Qwen3.6-27B --item-list $ITEMS --output-tag Qwen3.6-27B-video-teacher \
      --bench ${spec%%:*} --split ${spec##*:} --arms $NOTES $VANILLA --seeds 0 1 --tp 2 --render-workers 4 --max-num-seqs 16
done

# 2. matched SFT data: correct, student-replayable traces of both arms on the same questions
python -m lookaway.train.video_traces --item-list $ITEMS --traces 'outputs/video/Qwen3.6-27B-video-teacher/*/*/*/s*/generations*.jsonl' \
    --output-tag Qwen3.6-27B-video-teacher --notes-arm $NOTES --vanilla-arm $VANILLA --tokenizer models/Qwen3.6-27B \
    --out outputs/video/sft/matched

# 3. SFT of each arm (lr 1e-6, one epoch, batch 32), then a model directory from the HF export
python -m lookaway.train.sft train --data outputs/video/sft/matched/notes --model models/Qwen3.6-27B --name video-sft-notes \
    --recipe recipes/qwen3.6-27b-video-notes.py --gpus 8 --data-workers 0 -- engine.ulysses_sequence_parallel_size=2 \
    engine.param_offload=True engine.optimizer_offload=True data.use_dynamic_bsz=False data.micro_batch_size_per_gpu=1
python scripts/prepare_checkpoint.py $DA_SCRATCH/ckpt/video-sft-notes/global_step_<last>/huggingface models/Qwen3.6-27B \
    models/Qwen3.6-27B-video-sft-notes-v1

# 4. RL data: SFT + RL partitions, items all four teacher traces solved dropped, prompts capped at 46,567 tokens,
#    a_ref from the vanilla traces; writes <out>/<arm>/{train.parquet,recipe.py}
python -m lookaway.train.video_rl --items $ITEMS --partitions sft rl --max-prompt 46567 \
    --vanilla-traces outputs/video/Qwen3.6-27B-video-teacher/*/*/<vanilla arm id>/s*/generations*.jsonl \
    --solved-traces outputs/video/Qwen3.6-27B-video-teacher/*/*/*/s*/generations*.jsonl \
    --base-model models/Qwen3.6-27B --tokenizer models/Qwen3.6-27B --out outputs/video/rl/matched

# 5. GRPO with the read cost, 150 steps (vision tower and Gated DeltaNet decay frozen; the paper reports step 150)
DA_VIDEO_TRAIN=1 DA_VIDEO_LAZY_INPUTS=1 DA_VIDEO_RESPONSE_HEAD=1 DA_VIDEO_CLEAN_EXIT=1 \
python -m lookaway.train.rl train --data outputs/video/rl/matched/notes --model models/Qwen3.6-27B-video-sft-notes-v1 \
    --name video-rl-notes --steps 150 --save-freq 25 --gpus 8 --sp 2 --freeze visual.,A_log,dt_bias \
    --recipe outputs/video/rl/matched/notes/recipe.py -- \
    actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
python scripts/prepare_checkpoint.py $DA_SCRATCH/ckpt/video-rl-notes/global_step_150/actor/huggingface models/Qwen3.6-27B \
    models/Qwen3.6-27B-video-rl-notes-v1-s150
```

The vanilla arm runs the same commands with `vanilla` in place of `notes`. `recipes/qwen3.6-27b-video-{notes,vanilla}.py`
are the recipes of the paper's runs (step 4 writes the same files). The environment flags pass video inputs to the
actor as descriptors materialized at the actor (`DA_VIDEO_LAZY_INPUTS`), project the vocabulary only at response
positions (`DA_VIDEO_RESPONSE_HEAD`) and shut down video loaders cleanly (`DA_VIDEO_CLEAN_EXIT`). The training
question list was built with `scripts/video/build_items.py` and filtered with `scripts/video/blind_filter.py`
(questions the model answers without the video are dropped).

## Held-out evaluation

```bash
python scripts/heldout.py commands               # generation commands of every row x benchmark x shard
python scripts/heldout.py report --out outputs/video/heldout.json
python scripts/heldout.py --suite baselines commands|report     # 192 frames and VidCom2 (vLLM pruning at 0.75)
```

The report gives every row against base full-video thinking, H1 (LookAway RL vs base vanilla: accuracy-difference
lower bound above −2 points and decode-time ratio upper bound below 0.25) and H3 (LookAway RL vs vanilla RL: the same
accuracy bound, time ratio below 1) per benchmark, a pooled secondary and the thinking-dependent subset; intervals
resample videos (10,000 replicates).

## Mechanism analyses

`lookaway.mech` re-scores responses teacher-forced with an explicit layer loop over the HF checkpoint (exact fp32
attention, Gated DeltaNet states snapshotted) on a seeded question sample (`lookaway.mech.sample`):
`python -m lookaway.mech.score --model models/Qwen3.6-27B-video-rl-notes-v1-s150 --shard k/n` scores the questions on
one GPU each, `python -m lookaway.mech.supp --model ... --shard k/n` runs the supplementary interventions,
`python -m lookaway.mech.analyze` writes `results.json` and the figure data, `python -m lookaway.mech.export` the
data behind the paper's mechanism figures (`report/figdata/`; `uv sync --extra mech` adds matplotlib), and `scripts/mech/validate.py` checks the engine
against HF SDPA and the training mask.

## Notes

- "DA" in environment variables (`DA_VIDEO_ROOT`, `DA_MODEL_CACHE`, `DA_SCRATCH`, ...) and in the mask machinery
  refers to the masked-attention framework of Declarative Attention that this code generalizes.
- Generation used tensor parallelism 2 on 80 GB GPUs (H800); training one node of 8.
- Decode time is the roofline model above, not wall-clock time.

## License

Apache License 2.0 (`LICENSE`). Model weights, benchmarks and videos keep their own licenses.
