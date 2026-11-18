#!/usr/bin/env bash
# The zero-shot experiments of the paper as harness commands (Qwen3.6-27B unless noted; 768 frames at 2 fps, the
# harness default). Each run resumes its run directories; split work across GPU pairs with --shard k/n.
#   bash scripts/experiments.sh gate|nothink|e1|e2|e45|withdraw_k|budget|qvl [extra harness args, e.g. --shard 0/4]
# Outputs: outputs/video/<model>/<bench>-<split>/<frames>/<arm id>/s<seed>/. Reports: see each function.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-models/Qwen3.6-27B}
VAN=policies/video_vanilla_think.py
NOTES=policies/video_notes_tool_think.py
WD=policies/video_withdraw_think.py
gen() {  # <bench> <split> <seeds> <arms...> -- [harness args]
    local bench=$1 split=$2 seeds=$3
    shift 3
    python -m lookaway.video.harness generate --model "$MODEL" --bench "$bench" --split "$split" --tp 2 \
        --seeds $seeds "${EXTRA[@]}" --arms "$@"
}

gate() {  # access table: vanilla with and without thinking, LookAway (notes; notes + pins), swaps, Withdraw@start
    for bench in videommmu videoholmes; do
        gen "$bench" gate "0 1" "$VAN#think=0" "$VAN" "$NOTES" "$NOTES#keep=1"
        gen "$bench" gate "0" "swap:random:$NOTES#keep=1" "swap:siglip:$NOTES#keep=1" "$NOTES#blind=1" "$NOTES#blind=1,keep=1"
    done
    python -m lookaway.video.harness verify --model Qwen3.6-27B
    python scripts/video/decide_gate.py && python scripts/video/decide_efficiency.py
}

nothink() {  # LookAway without thinking (protocol g1)
    local nt=policies/video_notes_tool_nothink.py
    for bench in videommmu videoholmes; do
        gen "$bench" gate "0 1" "$nt" "$nt#keep=1"
        gen "$bench" gate "0" "$nt#blind=1"
    done
}

e1() {  # position-matched withdrawal (Withdraw@tau), fixed withdrawal at 512, notes with the video kept visible
    for bench in videommmu videoholmes; do
        gen "$bench" gate "0 1" "$WD#match=1" "$WD#at=512" policies/video_notes_visible_think.py
        gen "$bench" gate "1" "$NOTES#blind=1" "$NOTES#blind=1,keep=1"
    done
    python scripts/video/decide_e1.py
}

e2() {  # the notes without the video in the prompt (own notes / empty notes)
    for bench in videommmu videoholmes; do
        gen "$bench" gate "0 1" "policies/video_textonly_notes_think.py#src=own" "policies/video_textonly_notes_think.py#src=empty"
    done
    python scripts/video/report_e2.py
}

e45() {  # forced notes: own, another question's (swap), shuffled lines; notes + pins
    local fn=policies/video_forced_notes_think.py
    for bench in videommmu videoholmes; do
        gen "$bench" gate "0 1" "$fn#src=own" "$fn#src=swap" "$fn#src=shuffle"
        gen "$bench" gate "0 1" "$NOTES#keep=1"
    done
    python scripts/video/report_e45.py
}

withdraw_k() {  # Withdraw@K at K = 64, 128, 256 (512 is e1's)
    for bench in videommmu videoholmes; do
        gen "$bench" gate "0 1" "$WD#at=64" "$WD#at=128" "$WD#at=256"
    done
    python scripts/video/report_baselines_dev.py
}

budget() {  # Budget@N: s1's budget forcing of the thinking at N = 256, 512, 1024
    local bf=policies/video_budget_think.py
    for bench in videommmu videoholmes; do
        gen "$bench" gate "0 1" "$bf#budget=256" "$bf#budget=512" "$bf#budget=1024"
    done
    python scripts/video/report_baselines_dev.py && python scripts/video/s1_lenient.py
}

qvl() {  # Qwen3-VL-32B-Thinking (pure attention, hermes tool calls): access table, then Withdraw@tau at its own positions
    MODEL=models/Qwen3-VL-32B-Thinking
    for bench in videommmu videoholmes; do
        gen "$bench" gate "0 1" "$VAN" policies/video_notes_tool_think_qvl.py "policies/video_notes_tool_think_qvl.py#blind=1" \
            policies/video_vanilla_nothink_qvl.py
    done
    # Withdraw@tau reads the per-question positions of the paper's LookAway runs, pinned by sha256
    # (policies/video_withdraw_positions_qvl.json); scripts/video/qvl_positions.py --out <file> --pin derives new ones.
    for bench in videommmu videoholmes; do
        gen "$bench" gate "0 1" "policies/video_withdraw_think_qvl.py"
    done
    python scripts/video/report_qvl.py
}

what=$1
shift
EXTRA=("$@")
"$what"
