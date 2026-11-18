"""E1 positions: per gate question, where the zero-shot notes arm closed the book.

For VideoMMMU gate and Video-Holmes gate, the position of a question is the mean over seeds 0 and 1 (rounded half up)
of `policy_stats.hidden_at` (the number of response tokens when the put_away_video call completed) in the gate run of
policies/video_notes_tool_think.py (outputs/video/Qwen3.6-27B/<bench>-gate/<frames>/<notes arm id>).
A question whose notes run never called the tool on either seed takes its benchmark's median (counted).
The key is sha256("<frame config tag>/<bench>/<video>\\n<item.mcq()>")[:20], what policies/video_withdraw_think.py
computes from the rendered video uid and question. Writes policies/video_withdraw_positions.json (refuses to
overwrite) and prints its sha256, which the policy pins.

Usage (a host with the gate annotations): python scripts/video/e1_positions.py
"""
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lookaway.video import bench as B, frames as F  # noqa: E402
from lookaway.video.harness import parse_varm  # noqa: E402

NOTES = parse_varm("policies/video_notes_tool_think.py").id
CFG = F.FrameConfig().tag
OUT = ROOT / "policies" / "video_withdraw_positions.json"


def key(bench, video, mcq):
    return hashlib.sha256(f"{CFG}/{bench}/{video}\n{mcq}".encode()).hexdigest()[:20]


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; positions are frozen once built")
    positions, sources, summary = {}, {}, {}
    for bench in ("videommmu", "videoholmes"):
        items = B.split(bench, "gate")
        hidden = {}
        for seed in (0, 1):
            d = ROOT / "outputs/video/Qwen3.6-27B" / f"{bench}-gate" / CFG / NOTES / f"s{seed}"
            files = sorted(d.glob("generations*.jsonl"))
            if not files:
                raise SystemExit(f"no notes generations in {d}")
            for f in files:
                sources[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
                for line in f.read_text().splitlines():
                    r = json.loads(line)
                    h = (r.get("policy_stats") or {}).get("hidden_at")
                    if h is not None:
                        hidden.setdefault(r["id"], []).append(h)
        known = [int(sum(v) / len(v) + 0.5) for v in hidden.values()]
        median = int(statistics.median(known) + 0.5)
        fallback = 0
        for it in items:
            v = hidden.get(it.id)
            if not v:
                fallback += 1
            positions[key(bench, it.video, it.mcq())] = int(sum(v) / len(v) + 0.5) if v else median
        summary[bench] = {"questions": len(items), "median": median, "fallback_to_median": fallback,
                          "mean": sum(known) / len(known), "min": min(known), "max": max(known)}
    if len(positions) != sum(s["questions"] for s in summary.values()):
        raise SystemExit("key collision between questions")
    OUT.write_text(json.dumps({"rule": __doc__.split("\n\n")[1], "sources": sources, "summary": summary,
                               "positions": positions}, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1))
    print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
