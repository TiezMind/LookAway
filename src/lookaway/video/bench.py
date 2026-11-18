"""Long-video multiple-choice benchmarks: items, annotated evidence windows and seeded splits.

Annotations come from the Hugging Face snapshots scripts/download_video_data.sh places under
$DA_VIDEO_ROOT/raw/<repo>; videos from $DA_VIDEO_ROOT/videos/<bench>.

Splits are drawn by video, so all questions about a video stay together (they share one prefilled
video in a session): LVBench's "dev" split (20 videos) is the only data policies are tuned on;
LVBench "test" and every Video-MME split are held out.

The gate experiment adds two reasoning benchmarks:
- videommmu: VideoMMMU's Perception and Comprehension tracks (300 lecture videos, 600 ten-option
  MCQs; scripts/download_video_data.sh). Splits by video: "gate" is a
  seeded 100-video sample (200 questions) used for the gate only; "rest" is the other 200 videos.
- videoholmes: Video-Holmes, six-option MCQs about 1-5 minute films. "train" is the benchmark's own
  training release (233 films, disjoint from its test films), the only split the gate and protocol
  development may read; "gate" is a seeded 100-film sample of it; "test" is the 270-film test release.
"""
import os
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

VIDEO_ROOT = Path(os.environ.get("DA_VIDEO_ROOT", "/tmp/da_video"))
LETTERS = "ABCDEFGHIJKLMN"
SPLIT_SEED = 20261116
DEV_VIDEOS = {"lvbench": 20}
VAL_VIDEOS = {"lvbench": 10}
GATE_VIDEOS = {"videommmu": 100, "videoholmes": 100}


@dataclass(frozen=True)
class Item:
    bench: str
    id: str  # unique within the bench
    video: str  # video id: the file is videos/<bench without -suffix>/<video>.mp4
    question: str  # the stem, without options
    options: tuple  # option texts, without their letters
    answer: str  # the correct letter
    evidence: tuple = ()  # annotated evidence windows ((start_s, end_s), ...); () if none
    category: str = ""
    media_path: str = ""  # original relative filename when video IDs cannot be inverted safely

    def mcq(self):
        return self.question + "\n" + "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(self.options))


def video_path(item):
    bench = item.bench.partition("-")[0]
    if bench == "llavavideo":
        if not item.media_path:
            raise ValueError(f"{item.id}: missing original video path")
        return VIDEO_ROOT / "videos" / bench / item.media_path
    return VIDEO_ROOT / "videos" / bench / f"{item.video}.mp4"


def _raw(repo, pattern):
    hits = sorted((VIDEO_ROOT / "raw" / repo).glob(pattern))
    if not hits:
        raise FileNotFoundError(f"no {pattern} under {VIDEO_ROOT / 'raw' / repo}; run scripts/download_video_data.sh")
    return hits


def _clock(s):
    m, sec = s.strip().split(":")
    return int(m) * 60 + int(sec)


def parse_window(ref):
    """LVBench time_reference "mm:ss-mm:ss" (minutes may exceed 59) -> ((start_s, end_s),), or ()."""
    parts = str(ref).split("-")
    if len(parts) != 2 or "None" in parts:
        return ()
    a, b = _clock(parts[0]), _clock(parts[1])
    return ((min(a, b), max(a, b)),)


_LV_OPTION = re.compile(r"\n\(([A-D])\) ")


def _split_options(text):
    parts = _LV_OPTION.split(text)
    stem, rest = parts[0].strip(), parts[1:]
    letters, options = rest[0::2], tuple(o.strip() for o in rest[1::2])
    if "".join(letters) != LETTERS[:len(options)]:
        raise ValueError(f"unexpected options in {text!r}")
    return stem, options


@lru_cache(None)
def load(bench):
    import pandas as pd

    items = []
    if bench == "lvbench":
        (path,) = _raw("lmms-lab/LVBench", "data/*.parquet")
        for r in pd.read_parquet(path).itertuples():
            stem, options = _split_options(r.question)
            items.append(Item("lvbench", str(r.uid), r.key, stem, options, r.answer, parse_window(r.time_reference),
                              ",".join(r.question_type)))
    elif bench.startswith("videomme"):
        (path,) = _raw("lmms-eval/Video-MME", "videomme/*.parquet")
        duration = bench.partition("-")[2] or None  # videomme-long -> long
        for r in pd.read_parquet(path).itertuples():
            if duration and r.duration != duration:
                continue
            options = tuple(re.sub(r"^[A-D]\.\s*", "", o).strip() for o in r.options)
            items.append(Item(bench, r.question_id, r.videoID, r.question.strip(), options, r.answer, (), r.task_type))
    elif bench == "videommmu":
        for track in ("Perception", "Comprehension"):
            (path,) = _raw("lmms-lab/VideoMMMU", f"{track}/*.parquet")
            for r in pd.read_parquet(path).itertuples():
                options = tuple(str(o).strip() for o in r.options)
                if not 2 <= len(options) <= len(LETTERS) or r.answer not in LETTERS[:len(options)]:
                    raise ValueError(f"VideoMMMU {track}/{r.id}: {len(options)} options, answer {r.answer!r}")
                items.append(Item(bench, f"{track}/{r.id}", r.id, r.question.strip(), options, r.answer, (), track))
    elif bench == "videoholmes":
        import json

        for part, name in (("test", "test_Video-Holmes.json"), ("train", "train_Video-Holmes.json")):
            (path,) = _raw("TencentARC/Video-Holmes", name)
            for q in json.loads(path.read_text()):
                letters = sorted(q["Options"])
                if "".join(letters) != LETTERS[:len(letters)] or q["Answer"] not in letters:
                    raise ValueError(f"Video-Holmes {part}/{q['Question ID']}: options {letters}, answer {q['Answer']!r}")
                items.append(Item(bench, f"{part}/{q['Question ID']}", q["video ID"], q["Question"].strip(),
                                  tuple(str(q["Options"][k]).strip() for k in letters), q["Answer"], (),
                                  f"{part}:{q['Question Type']}"))
    elif bench == "llavavideo":
        import json

        (path,) = _raw("lmms-lab/LLaVA-Video-178K", "2_3_m_academic_v0_1/2_3_m_academic_mc_v0_1_qa_processed.json")
        option = re.compile(r"^([A-H])\. (.+)$")
        for row_index, r in enumerate(json.loads(path.read_text())):
            # The video id is the file's path under the bucket's tars, without the extension (it names frame caches).
            video = r["video"].rsplit(".", 1)[0].replace("/", "__")
            conv = r["conversations"]
            for t in range(0, len(conv) - 1, 2):
                lines = conv[t]["value"].replace("<image>\n", "").strip().split("\n")
                found = [(k, m) for k, l in enumerate(lines) if (m := option.match(l))]
                letters = "".join(m.group(1) for _, m in found)
                answer = conv[t + 1]["value"].strip()[:1]
                if len(found) < 2 or letters != LETTERS[:len(letters)] or answer not in letters:
                    raise ValueError(f"LLaVA-Video {r['id']} turn {t}: options {letters!r}, answer {answer!r}")
                stem = "\n".join(lines[:found[0][0]]).strip()
                # A video occurs in several annotation rows, each restarting its conversation at turn zero.
                items.append(Item(bench, f"{video}/{row_index}/{t // 2}", video, stem, tuple(m.group(2).strip() for _, m in found),
                                  answer, (), r["video"].split("/")[1], r["video"]))
    else:
        raise ValueError(f"unknown bench {bench}")
    return tuple(items)


def split(bench, name):
    """Items of a split, all by video. LVBench: "dev" (search), "val" (confirming search decisions), "test"
    (frozen until the policy is). VideoMMMU: "gate" (the gate's seeded video sample) and "rest". Video-Holmes:
    "train" (the benchmark's training release), "gate" (a seeded sample of train), "test", and "trainrest" (train
    without the gate's films: training data of the training runs). LLaVA-Video: "train" (everything; only
    training uses it). Any bench: "all"."""
    items = load(bench)
    if name == "all" or (bench == "llavavideo" and name == "train"):
        return items
    if bench == "videoholmes":
        if name not in ("train", "gate", "test", "trainrest"):
            raise ValueError(f"unknown split {name} of {bench}")
        part = [it for it in items if it.category.startswith(("test:" if name == "test" else "train:"))]
        if name in ("train", "test"):
            return tuple(part)
        videos = sorted({it.video for it in part})
        keep = set(random.Random(f"{SPLIT_SEED}:{bench}:gate").sample(videos, GATE_VIDEOS[bench]))
        return tuple(it for it in part if (it.video in keep) == (name == "gate"))
    if bench == "videommmu":
        if name not in ("gate", "rest"):
            raise ValueError(f"unknown split {name} of {bench}")
        videos = sorted({it.video for it in items})
        gate = set(random.Random(f"{SPLIT_SEED}:{bench}:gate").sample(videos, GATE_VIDEOS[bench]))
        return tuple(it for it in items if (it.video in gate) == (name == "gate"))
    if name not in ("dev", "val", "test"):
        raise ValueError(f"unknown split {name}")
    videos = sorted({it.video for it in items})
    dev = set(random.Random(f"{SPLIT_SEED}:{bench}").sample(videos, DEV_VIDEOS[bench]))
    val = set(random.Random(f"{SPLIT_SEED}:{bench}:val").sample(sorted(set(videos) - dev), VAL_VIDEOS[bench]))
    part = {"dev": dev, "val": val, "test": set(videos) - dev - val}[name]
    return tuple(it for it in items if it.video in part)


def by_video(items):
    out = {}
    for it in items:
        out.setdefault(it.video, []).append(it)
    return out
