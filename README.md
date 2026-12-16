<h1 align="center">LookAway</h1>

<p align="center">
  <strong>Do VLMs Need to Keep Looking at Long Videos?</strong><br>
  Write It Down, Then Look Away
</p>

<p align="center">
  <a href="https://tiezmind.github.io/LookAway/"><img src="https://img.shields.io/badge/Project-Page-096658?style=flat-square" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2611.24259"><img src="https://img.shields.io/badge/arXiv-2611.24259-B31B1B?style=flat-square" alt="arXiv 2611.24259"></a>
  <a href="https://tiezmind.github.io/LookAway/lookaway.pdf"><img src="https://img.shields.io/badge/Paper-PDF-2563EB?style=flat-square" alt="Paper PDF"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/Qwen/Qwen3.6-27B"><img src="https://img.shields.io/badge/Hugging%20Face-Qwen3.6--27B-F2B740?logo=huggingface" alt="Qwen3.6-27B on Hugging Face"></a>
  <a href="src/lookaway/vllm_plugin.py"><img src="https://img.shields.io/badge/vLLM-0.29.0-6747C7" alt="vLLM 0.29.0 plugin"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-357A64" alt="Apache 2.0 license"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#reproduction">Reproduction</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<!-- Paper source: figures/introduction_fig_1_v3.pdf -->
<p align="center">
  <img src="docs/figures/teaser.png" width="100%" alt="Full-video thinking and LookAway compared, with zero-shot accuracy and decode-cost results on two development splits">
  <br>
  <sub>Figure 1. Full-video thinking and LookAway, with zero-shot withdrawal results on the VideoMMMU and Video-Holmes development splits.</sub>
</p>

## Overview

Long-video reasoning can take thousands of tokens. With full-video attention, every decoding step reads the video's key–value (KV) cache. **LookAway** asks the model to write question-specific, timestamped notes in a `put_away_video(notes)` call. When the model closes the call, the inference engine masks the video's KV blocks. The model uses its notes and the question to finish answering in the same response.

## Results

On three held-out benchmarks, **LookAway RL uses 2.3–4.7% of the modeled decode cost of full-video thinking**. Compared with the matched full-video RL baseline, it generates more response tokens and reads only **27–35% as many KV positions**.

Each cell reports **accuracy ↑ / relative decode cost ↓** for Qwen3.6-27B over two seeds. Cost is normalized to full-video thinking on each benchmark and estimated using the paper's single-B200 roofline model. [Cost model](src/lookaway/roofline.py)

| Method | Video-Holmes | VideoMMMU | LVBench |
|:---|---:|---:|---:|
| Full-video thinking | 59.1% / 1.000× | 88.2% / 1.000× | **66.5%** / 1.000× |
| Full video, non-thinking | 58.6% / 0.102× | 86.8% / 0.200× | 66.3% / 0.060× |
| LookAway, zero-shot | 57.5% / 0.119× | 86.8% / 0.127× | 65.5% / 0.155× |
| Full-video RL | 62.1% / 0.062× | **88.5%** / 0.119× | 63.6% / 0.052× |
| **LookAway RL** | **62.3% / 0.036×** | 87.0% / **0.047×** | 63.7% / **0.023×** |

## Method

<!-- Paper source: figures/method_v4.pdf -->
<p align="center">
  <img src="docs/figures/method.png" width="100%" alt="LookAway's tool call and response, compaction of the attention block table, and training with a KV-read penalty">
</p>

- **Inference.** A per-request state machine compacts the block table for the full-attention layers when the call closes. The harness checks the plugin's read counts by replaying the same masking policy offline. [vLLM plugin](src/lookaway/vllm_plugin.py) · [Offline accounting](src/lookaway/accounting.py)
- **Training.** Supervised fine-tuning (SFT) replays the base model's correct responses under the inference-time mask. GRPO rewards correct answers and charges each token for subsequent KV reads, giving the model credit for closing the call earlier. [Training code](src/lookaway/train) · [Recipes](recipes)

## Quick start

Use Linux x86_64 with Python 3.12, `uv`, `ffmpeg`, `ffprobe`, and `unzip`. The evaluation environment uses vLLM 0.29.0 and PyTorch 2.13.0 with CUDA 12.9 builds. The paper ran generation with tensor parallelism across two 80 GB H800 GPUs. [Evaluation package versions](envs/eval-packages.txt) · [Training package versions](envs/train-packages.txt)

### 1. Install

```bash
git clone https://github.com/TiezMind/LookAway.git
cd LookAway
uv sync
source .venv/bin/activate
```

### 2. Prepare the model and videos

```bash
bash scripts/download_models.sh Qwen/Qwen3.6-27B
bash scripts/download_video_data.sh videoholmes
python -m lookaway.video.harness frames --bench videoholmes
```

The model is saved to `models/Qwen3.6-27B`. Videos and frame caches live under `DA_VIDEO_ROOT`, which defaults to `/tmp/da_video`.

### 3. Compare LookAway with full-video thinking

Run both policies on one Video-Holmes development video. The `lookaway-demo` output tag keeps this run in `outputs/video/lookaway-demo/`.

```bash
python -m lookaway.video.harness generate \
  --model models/Qwen3.6-27B --bench videoholmes --split gate \
  --arms policies/video_vanilla_think.py policies/video_notes_tool_think.py \
  --seeds 0 --tp 2 --limit-videos 1 --output-tag lookaway-demo

python -m lookaway.video.harness verify --model lookaway-demo
```

## Reproduction

### Models and datasets

Use the steps above for Qwen3.6-27B and Video-Holmes. Download the other evaluation datasets and build their frame caches. The default cache samples at 2 fps, with up to 768 frames per video and 230,400 pixels per frame (`f768-fps2-px230400`).

```bash
bash scripts/download_video_data.sh videommmu lvbench
for bench in videommmu lvbench; do
  python -m lookaway.video.harness frames --bench "$bench" --workers 64
done
```

| Benchmark | Development splits | Held-out split | Training split |
|:---|:---|:---|:---|
| Video-Holmes | `gate` (661 questions) | `test` (1,837) | `trainrest` |
| VideoMMMU | `gate` (200) | `rest` (400) | — |
| LVBench | `dev`, `val` | `test` (1,095) | — |

Splits are seeded and grouped by video. The downloader retrieves gated VideoMMMU from a ModelScope mirror and verifies it against the Hugging Face Hub's SHA-256 hashes. [Split definitions](src/lookaway/video/bench.py) · [Dataset downloader](scripts/download_video_data.sh)

### Zero-shot experiments

The `gate` experiment compares video access strategies on Video-Holmes and VideoMMMU. Prepare the frame-level similarities used by its SigLIP swap control before running it.

```bash
bash scripts/download_models.sh google/siglip2-so400m-patch14-384
for bench in videoholmes videommmu; do
  python scripts/video/siglip_scores.py \
    --model models/siglip2-so400m-patch14-384 --bench "$bench" --split gate --device cuda
done
bash scripts/experiments.sh gate
```

Run `bash scripts/download_models.sh Qwen/Qwen3-VL-32B-Thinking` before running `qvl`.

| Command | Experiment |
|:---|:---|
| `bash scripts/experiments.sh e1` | Matched-step withdrawal (Withdraw@τ), fixed withdrawal at 512 tokens, and notes with the video visible |
| `bash scripts/experiments.sh e2` | Own or empty notes with the video omitted from the prompt |
| `bash scripts/experiments.sh e45` | Forced own, swapped, or shuffled notes and the notes-plus-pins control |
| `bash scripts/experiments.sh withdraw_k` | Fixed withdrawal at 64, 128, or 256 tokens |
| `bash scripts/experiments.sh budget` | s1 thinking-budget forcing at 256, 512, or 1,024 tokens |
| `bash scripts/experiments.sh nothink` | LookAway without thinking |
| `bash scripts/experiments.sh qvl` | Zero-shot Qwen3-VL-32B-Thinking, a pure-attention model |

Pass `--shard 0/4` to run one of four video shards, with `CUDA_VISIBLE_DEVICES` set for each GPU pair. Generations are saved under `outputs/video/<model>/<bench>-<split>/<frame-tag>/<arm-id>/s<seed>/`. [Experiment launcher](scripts/experiments.sh)

<details>
<summary>Policy files and control options</summary>

| Arm | Policy | Options |
|:---|:---|:---|
| Full-video thinking | [video_vanilla_think.py](policies/video_vanilla_think.py) | `#think=0` for non-thinking |
| LookAway | [video_notes_tool_think.py](policies/video_notes_tool_think.py) | `#keep=1` to pin clips, `#blind=1` for Withdraw@start |
| Non-thinking LookAway | [video_notes_tool_nothink.py](policies/video_notes_tool_nothink.py) | |
| Withdraw@τ / Withdraw@K | [video_withdraw_think.py](policies/video_withdraw_think.py) | `#match=1` for the matched step, `#at=K` for a fixed step |
| Budget@N | [video_budget_think.py](policies/video_budget_think.py) | `#budget=N` |
| Notes with video visible (E1) | [video_notes_visible_think.py](policies/video_notes_visible_think.py) | |
| Notes without video in the prompt (E2) | [video_textonly_notes_think.py](policies/video_textonly_notes_think.py) | `#src=own` or `#src=empty` |
| Forced notes (E5) | [video_forced_notes_think.py](policies/video_forced_notes_think.py) | `#src=own`, `#src=swap`, or `#src=shuffle` |
| Qwen3-VL variants | [policies/](policies) | `video_*_qvl.py` uses Hermes tool calls |
| Clip swap controls | `swap:random:` or `swap:siglip:` prefix | Show random or SigLIP-ranked clips in place of the pinned clips |

Policy dependencies and the controls' positions and notes files are pinned by SHA-256. Output arm IDs include the policy hash. Release edits to package names and comments change these IDs relative to the original runs cited in the pinned files.

</details>

### Training

The paper trained both arms on one node of eight 80 GB GPUs, using the same questions and reward. The frozen list covers Video-Holmes `trainrest` and the 2–3-minute academic subset of LLaVA-Video-178K. It excludes questions answered by the model without the video. [Training items](data/video/train_items.jsonl) · [Item builder](scripts/video/build_items.py) · [Blind filter](scripts/video/blind_filter.py)

<p align="center">
  <img src="docs/figures/training.png" width="100%" alt="Training accuracy, response length and decode KV reads for LookAway RL and full-video RL over 150 steps">
  <br>
  <sub>Training curves show 10-step moving averages. The dashed line tracks how many response tokens are generated while the video is visible.</sub>
</p>

<details>
<summary>Run teacher generation, SFT, and read-cost GRPO</summary>

Use the separate training environment and prepare the LLaVA-Video frames.

```bash
uv sync --project envs/train
source envs/train/.venv/bin/activate
export DA_SCRATCH="${DA_SCRATCH:-/tmp/da_train}"

bash scripts/download_video_data.sh llavavideo
python -m lookaway.video.harness frames --bench llavavideo --workers 64
```

**1. Generate teacher traces** for both policies and two seeds. Teacher generation uses `t2` (32K-token cap) and RL rollouts use `t2s` (8,192-token cap).

```bash
BASE_MODEL=models/Qwen3.6-27B
NOTES=policies/video_notes_tool_think.py
VANILLA=policies/video_vanilla_think.py
ITEMS=data/video/train_items.jsonl
TEACHER_TAG=Qwen3.6-27B-video-teacher
TRACES="outputs/video/$TEACHER_TAG"

for spec in llavavideo:train videoholmes:trainrest; do
  python -m lookaway.video.harness generate \
    --model "$BASE_MODEL" --item-list "$ITEMS" --output-tag "$TEACHER_TAG" \
    --bench "${spec%%:*}" --split "${spec##*:}" \
    --arms "$NOTES" "$VANILLA" --seeds 0 1 --tp 2 --render-workers 4 --max-num-seqs 16
done
```

**2. Build matched SFT data** by selecting correct, replayable traces for questions solved under both policies.

```bash
python -m lookaway.train.video_traces \
  --item-list "$ITEMS" --traces "$TRACES/*/*/*/s*/generations*.jsonl" \
  --output-tag "$TEACHER_TAG" --notes-arm "$NOTES" --vanilla-arm "$VANILLA" \
  --tokenizer "$BASE_MODEL" --out outputs/video/sft/matched
```

**3. Train SFT for one epoch** at learning rate `1e-6` and batch size 32, then prepare the Hugging Face export.

```bash
ARM=notes
python -m lookaway.train.sft train \
  --data "outputs/video/sft/matched/$ARM" --model "$BASE_MODEL" --name "video-sft-$ARM" \
  --recipe "recipes/qwen3.6-27b-video-$ARM.py" --gpus 8 --data-workers 0 -- \
  engine.ulysses_sequence_parallel_size=2 engine.param_offload=True engine.optimizer_offload=True \
  data.use_dynamic_bsz=False data.micro_batch_size_per_gpu=1

SFT_CKPT=$(find "$DA_SCRATCH/ckpt/video-sft-$ARM" -mindepth 1 -maxdepth 1 \
  -type d -name 'global_step_*' | sort -V | tail -n 1)
SFT_MODEL="models/Qwen3.6-27B-video-sft-$ARM-v1"
python scripts/prepare_checkpoint.py "$SFT_CKPT/huggingface" "$BASE_MODEL" "$SFT_MODEL"
```

**4. Build matched RL data.** The builder drops questions solved by all four teacher traces, caps prompts at 46,567 tokens, and obtains each question's reference read cost from the vanilla traces.

```bash
VANILLA_ID=$(python -c 'import sys; from lookaway.harness import parse_arm; print(parse_arm(sys.argv[1]).id)' "$VANILLA")
python -m lookaway.train.video_rl \
  --items "$ITEMS" --partitions sft rl --max-prompt 46567 \
  --vanilla-traces "$TRACES"/*/*/"$VANILLA_ID"/s*/generations*.jsonl \
  --solved-traces "$TRACES"/*/*/*/s*/generations*.jsonl \
  --base-model "$BASE_MODEL" --tokenizer "$BASE_MODEL" --out outputs/video/rl/matched
```

**5. Train GRPO for 150 steps** with the vision tower and Gated DeltaNet decay parameters frozen. Export step 150 for evaluation.

```bash
DA_VIDEO_TRAIN=1 DA_VIDEO_LAZY_INPUTS=1 DA_VIDEO_RESPONSE_HEAD=1 DA_VIDEO_CLEAN_EXIT=1 \
python -m lookaway.train.rl train \
  --data "outputs/video/rl/matched/$ARM" --model "$SFT_MODEL" --name "video-rl-$ARM" \
  --steps 150 --save-freq 25 --gpus 8 --sp 2 --freeze visual.,A_log,dt_bias \
  --recipe "outputs/video/rl/matched/$ARM/recipe.py" -- \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True

python scripts/prepare_checkpoint.py "$DA_SCRATCH/ckpt/video-rl-$ARM/global_step_150/actor/huggingface" \
  "$BASE_MODEL" "models/Qwen3.6-27B-video-rl-$ARM-v1-s150"
```

Step 4 writes `train.parquet` and `recipe.py` for both arms. To reproduce the full-video model, set `ARM=vanilla` in step 3 and repeat steps 3 and 5.

`DA_VIDEO_LAZY_INPUTS` materializes video inputs at the actor, `DA_VIDEO_RESPONSE_HEAD` projects the vocabulary at response positions, and `DA_VIDEO_CLEAN_EXIT` shuts down video loaders at the end of training. The `DA_` prefix comes from the Declarative Attention framework.

</details>

### Held-out evaluation

The command generator prints one generation command per model, benchmark, and shard. Run those commands with the base model and the SFT and RL exports from [Training](#training), then build the report.

```bash
python scripts/heldout.py commands
# Run the printed generation commands before reporting.
python scripts/heldout.py report --out outputs/video/heldout.json
```

The report compares LookAway RL with full-video thinking (H1) and matched full-video RL (H3). Both tests require the lower confidence bound on the accuracy difference to exceed −2 points. The upper confidence bound on relative cost must be below 0.25 for H1 and 1.0 for H3. The report includes pooled results and the thinking-dependent subset, with intervals from 10,000 bootstrap replicates grouped by video. [Evaluation script](scripts/heldout.py)

<details>
<summary>Evaluate 192-frame and VidCom2 baselines</summary>

Derive the 192-frame cache from the full cache. The suite also runs VidCom2 with 75% token pruning.

```bash
for spec in videoholmes:test videommmu:rest lvbench:test; do
  python scripts/video/derive_frames.py \
    --src f768-fps2-px230400 --dst f192-fps2-px230400 \
    --bench "${spec%%:*}" --split "${spec##*:}"
done

python scripts/heldout.py --suite baselines commands
# Run the printed generation commands before reporting.
python scripts/heldout.py --suite baselines report
```

</details>

### Mechanism analyses

Teacher-forced re-scoring uses exact fp32 attention and snapshots of the Gated DeltaNet state to measure decode-time reads, run knockouts, and test state replacement. [Mechanism analysis code](src/lookaway/mech) · [Engine validation script](scripts/mech/validate.py)

<details>
<summary>Score interventions and export figure data</summary>

```bash
uv sync --extra mech
source .venv/bin/activate
MECH_MODEL=models/Qwen3.6-27B-video-rl-notes-v1-s150

python -m lookaway.mech.score --model "$MECH_MODEL" --shard 0/1
python -m lookaway.mech.supp --model "$MECH_MODEL" --shard 0/1
python -m lookaway.mech.analyze
python -m lookaway.mech.export
```

Each shard runs on one GPU. The analysis writes `outputs/mech/results.json`, and the export writes the paper's mechanism figure data to `report/figdata/`.

</details>

## Repository layout

| Path | Contents |
|:---|:---|
| [src/lookaway/](src/lookaway) | Inference engine, policy API, attention accounting, and cost model |
| [src/lookaway/video/](src/lookaway/video) | Video benchmarks, frame caching, prompts, generation, and multiple-choice scoring |
| [src/lookaway/train/](src/lookaway/train) | SFT and GRPO on verl, rollout server, masks, and rewards |
| [src/lookaway/mech/](src/lookaway/mech) | Teacher-forced analysis and figure exports |
| [policies/](policies) · [recipes/](recipes) | Evaluation arms and the paper's training settings |
| [scripts/](scripts) · [tests/](tests) | Downloaders, experiment launchers, reports, and unit tests |

Run the CPU unit tests from the repository root with `uv run --project envs/train pytest -q`. Tokenization tests use the tokenizer files from `models/Qwen3.6-27B` and `models/Qwen3-VL-32B-Thinking` when available. [Engine test policy](tests/fixtures/policies/da_v2.py)

## Citation

```bibtex
@article{li2026lookaway,
  title   = {Do {VLMs} Need to Keep Looking at Long Videos? Write It Down, Then Look Away},
  author  = {Li, Pengyu and Gao, Zhitao and Zhang, Lingling and Wang, Heng and
             Ma, Chengqian and Wang, WenHao and Huang, Wenxuan and Zheng, Chen and Liu, Jun},
  journal = {arXiv preprint arXiv:2611.24259},
  year    = {2026},
  doi     = {10.48550/arXiv.2611.24259},
  url     = {https://arxiv.org/abs/2611.24259}
}
```

## License

This repository is released under the Apache License 2.0. Model weights, benchmarks, and videos retain their respective licenses. [License](LICENSE)
