"""SigLIP similarity of each question to each sampled frame, the external selector of the DA-v2 test.

For every item of the split, the cosine similarity between the SigLIP text embedding of the question
stem (without the options, as a retriever sees a query) and the image embedding of each sampled frame
of its video. The harness's siglip control ranks clips by their best frame (lookaway.video.harness.siglip_rank)
and shows as many top clips as the model declared. Frame embeddings are cached per video under
--cache, so an interrupted run resumes; the result is written atomically to siglip_path(bench, frames),
merged with the items it already holds.

Usage: DA_VIDEO_ROOT=... python scripts/video/siglip_scores.py --model <siglip dir> [--split dev] [--device cuda]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from lookaway.video import bench as B  # noqa: E402
from lookaway.video import frames as F  # noqa: E402
from lookaway.video.harness import siglip_path  # noqa: E402


def _features(out):
    return out if hasattr(out, "norm") else out.pooler_output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", default="lvbench")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--frames", default="f768-fps2-px230400")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cache", default="/tmp/da_video/siglip_cache")
    ap.add_argument("--limit-frames", type=int, help="test runs: embed only the first n frames of each video")
    a = ap.parse_args()
    import torch
    from transformers import AutoModel, AutoProcessor

    torch.set_grad_enabled(False)
    dtype = torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
    proc = AutoProcessor.from_pretrained(a.model)
    cfg = F.FrameConfig.parse(a.frames)
    items = B.split(a.bench, a.split)
    cache = Path(a.cache) / Path(a.model).name / a.frames / a.bench
    cache.mkdir(parents=True, exist_ok=True)
    out_path = siglip_path(a.bench, a.frames)
    result = json.loads(out_path.read_text()) if out_path.exists() else {}
    if result and result["model"] != Path(a.model).name:
        raise SystemExit(f"{out_path} holds scores of {result['model']}")
    sims = result.get("sims", {})
    todo = [it for it in items if it.id not in sims]
    by_video = {}
    for it in todo:
        if F.cache_paths(cfg, a.bench, it.video)[1].exists():
            by_video.setdefault(it.video, []).append(it)
    missing = len({it.video for it in todo}) - len(by_video)
    if missing:
        print(f"no frames yet for {missing} videos (skipped; rerun later)", flush=True)
    t0 = time.time()
    for n, (video, its) in enumerate(sorted(by_video.items()), 1):
        emb_path = cache / f"{video}.npy"
        if emb_path.exists():
            emb = np.load(emb_path)
        else:
            frames, _ = F.load(cfg, a.bench, video)
            frames = frames[: a.limit_frames] if a.limit_frames else frames
            parts = []
            for i in range(0, len(frames), a.batch):
                px = proc(images=list(np.asarray(frames[i:i + a.batch])), return_tensors="pt")["pixel_values"]
                f = _features(model.get_image_features(pixel_values=px.to(a.device, dtype)))
                parts.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
            emb = np.concatenate(parts)
            if not a.limit_frames:
                np.save(emb_path, emb)
        tx = proc(text=[it.question for it in its], padding="max_length", max_length=64, truncation=True,
                  return_tensors="pt")
        t = _features(model.get_text_features(input_ids=tx["input_ids"].to(a.device)))
        t = torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy()
        for it, row in zip(its, t @ emb.T):
            sims[it.id] = [round(float(x), 4) for x in row]
        print(f"{time.strftime('%H:%M:%S')} {n}/{len(by_video)} {video}: {len(emb)} frames, {len(its)} questions, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if a.limit_frames:
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"model": Path(a.model).name, "frames": a.frames, "text": "question stem",
                                   "clip_score": "max over frames", "sims": sims}))
        os.replace(tmp, out_path)
    if a.limit_frames:
        print(json.dumps({k: v[:5] for k, v in list(sims.items())[:3]}))


if __name__ == "__main__":
    main()
