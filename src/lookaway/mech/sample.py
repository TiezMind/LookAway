"""The sample of the mechanism analyses (fixed before any scoring run).

Seed-0 responses on the gate splits of Video-Holmes and VideoMMMU. A question is eligible when its full-video,
LookAway, Notes + video and Withdraw@start (blind) seed-0 records exist and both notes arms closed their call (tau set).
  dependent  full-video thinking right and Withdraw@start wrong (the questions whose answer needs the video at decode
             time); all eligible ones are taken;
  random     RANDOM_TOTAL further eligible questions, allocated to the benchmarks in proportion to their remaining
             eligible pools and drawn with random.Random(f"{SALT}:{bench}").
"""
import json
import random

from . import items as I

BENCHES = ("videoholmes", "videommmu")
RANDOM_TOTAL = 65
SALT = "mech-prereg-v1"


def build():
    out, log = [], {}
    pools = {}
    for bench in BENCHES:
        R = {k: I.records(bench, k, 0) for k in ("vanilla", "lookaway", "notesvis", "blind")}
        elig, excluded = [], []
        for qid in sorted(R["vanilla"]):
            ok = all(qid in R[k] for k in R) and R["lookaway"][qid]["policy_stats"].get("hidden_at") and \
                R["notesvis"][qid]["policy_stats"].get("hidden_at")
            (elig if ok else excluded).append(qid)
        dep = [q for q in elig if R["vanilla"][q]["correct"] and not R["blind"][q]["correct"]]
        pools[bench] = [q for q in elig if q not in set(dep)]
        out += [{"bench": bench, "qid": q, "group": "dependent"} for q in dep]
        log[bench] = {"questions": len(R["vanilla"]), "eligible": len(elig), "excluded": excluded, "dependent": len(dep)}
    total = sum(len(p) for p in pools.values())
    alloc = {b: round(RANDOM_TOTAL * len(p) / total) for b, p in pools.items()}
    alloc[BENCHES[0]] += RANDOM_TOTAL - sum(alloc.values())
    for bench in BENCHES:
        pick = sorted(random.Random(f"{SALT}:{bench}").sample(pools[bench], alloc[bench]))
        out += [{"bench": bench, "qid": q, "group": "random"} for q in pick]
        log[bench]["random"] = alloc[bench]
    return out, log


if __name__ == "__main__":
    s, log = build()
    print(json.dumps(log | {"total": len(s)}, indent=1))
