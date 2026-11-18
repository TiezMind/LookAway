"""E5 notes: per gate question, the zero-shot notes arm's own notes and two corruptions, for forced-notes arms.

From the seed-0 gate run of policies/video_notes_tool_think.py (outputs/video/Qwen3.6-27B/<bench>-gate/.../s0), the
notes of a question are the text the model wrote between "<parameter=notes>\\n" and "\\n</parameter>" of its first
put_away_video call; a question whose seed-0 call never completed takes its seed-1 notes (counted). Per question:
  own      those notes, unchanged;
  swap     the notes of another question of the same benchmark whose video differs: questions sorted by (video, id),
           each takes the notes of the question half the list further on (wrapping), skipping same-video ones;
  shuffle  its own notes with their units in a different order (lines if there are several, else sentences, else
           words), random.Random(key) shuffling until the order differs (unchanged only for a single unit).
Keys as policies/video_withdraw_think.py (sha256 of "<frames>/<bench>/<video>\\n<mcq>", 20 hex). Writes
policies/video_forced_notes_base.json (refuses to overwrite) and prints its sha256, which the policy pins.
Usage (a host with the gate annotations): python scripts/video/e5_notes.py
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lookaway.video import bench as B, frames as F  # noqa: E402
from lookaway.video.harness import parse_varm  # noqa: E402

NOTES = parse_varm("policies/video_notes_tool_think.py").id
CFG = F.FrameConfig().tag
OUT = ROOT / "policies" / "video_forced_notes_base.json"
PATTERN = re.compile(r"<parameter=notes>\n(.*?)\n</parameter>", re.DOTALL)


def key(bench, video, mcq):
    return hashlib.sha256(f"{CFG}/{bench}/{video}\n{mcq}".encode()).hexdigest()[:20]


def units(text):
    for sep in ("\n", ". ", " "):
        parts = [p for p in text.split(sep) if p.strip()]
        if len(parts) > 1:
            return parts, sep
    return [text], "\n"


def shuffled(text, seed):
    parts, sep = units(text)
    if len(parts) < 2:
        return text
    rng, order = random.Random(seed), list(range(len(parts)))
    while order == sorted(order):
        rng.shuffle(order)
    return sep.join(parts[i] for i in order)


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; the notes are frozen once built")
    out, sources, summary = {}, {}, {}
    for bench in ("videommmu", "videoholmes"):
        notes, from_seed1 = {}, 0
        for seed in (0, 1):
            d = ROOT / "outputs/video/Qwen3.6-27B" / f"{bench}-gate" / CFG / NOTES / f"s{seed}"
            for f in sorted(d.glob("generations*.jsonl")):
                sources[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
                for line in f.read_text().splitlines():
                    r = json.loads(line)
                    m = PATTERN.search(r.get("response") or "")
                    if m and r["id"] not in notes:
                        notes[r["id"]] = m.group(1)
                        from_seed1 += seed
        items = sorted(B.split(bench, "gate"), key=lambda it: (it.video, it.id))
        missing = [it.id for it in items if it.id not in notes]
        if missing:
            raise SystemExit(f"{bench}: {len(missing)} questions without notes in seed 0")
        n = len(items)
        for i, it in enumerate(items):
            j = (i + n // 2) % n
            while items[j].video == it.video:
                j = (j + 1) % n
            k = key(bench, it.video, it.mcq())
            out[k] = {"own": notes[it.id], "swap": notes[items[j].id], "shuffle": shuffled(notes[it.id], k)}
        summary[bench] = {"questions": n, "from_seed1": from_seed1, "mean_chars": sum(len(v) for v in notes.values()) / n,
                          "shuffle_unchanged": sum(out[key(bench, it.video, it.mcq())]["shuffle"] == notes[it.id] for it in items)}
    OUT.write_text(json.dumps({"rule": __doc__.split("\n\n")[1], "sources": sources, "summary": summary, "notes": out},
                              indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1))
    print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
