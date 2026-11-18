#!/usr/bin/env bash
# Benchmarks and training videos under $DA_VIDEO_ROOT (default /tmp/da_video): annotations in raw/<repo>/, videos in
# videos/<bench>/. Idempotent; every Hub LFS file is checked against the sha256 the Hub publishes.
#   Video-Holmes   TencentARC/Video-Holmes (evaluation "test"; its training release gives "trainrest" for training)
#   VideoMMMU      lmms-eval/VideoMMMU is gated on the Hub; fetched from the ModelScope mirror and checked against the
#                  Hub's hashes (scripts/video/fetch_videommmu.py, check_videommmu.py)
#   LVBench        lmms-lab/LVBench
#   LLaVA-Video    lmms-lab/LLaVA-Video-178K, the 2-3 minute academic bucket (~91 GB), training only
# Usage: scripts/download_video_data.sh [videoholmes] [videommmu] [lvbench] [llavavideo]   (default: all)
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
V="${DA_VIDEO_ROOT:-/tmp/da_video}"
dl="python3 $root/scripts/hf_parallel_download.py"
mkdir -p "$V/raw" "$V/videos"
log() { echo "[$(date '+%F %T')] $*"; }

unpack_zip() {  # <archive dir> <bench> <pattern>: unzip every archive once into the bench's video directory
    local src="$1" out="$V/videos/$2"
    mkdir -p "$out"
    find "$src" -name "$3" | sort | while read -r z; do
        [[ -e "$z.unpacked" ]] && continue
        unzip -q -o -j "$z" '*.mp4' '*.mkv' '*.webm' -d "$out" 2> /dev/null || true
        touch "$z.unpacked"
    done
    log "$2: $(find "$out" -type f | wc -l) video files"
}

videoholmes() {
    local d="$V/raw/TencentARC/Video-Holmes"
    [[ -e "$d/.download_complete" ]] || $dl TencentARC/Video-Holmes "$d" --repo-type dataset --workers 32 --chunk-mb 16
    unpack_zip "$d" videoholmes 'videos.zip'
}

videommmu() {
    local d="$V/raw/lmms-lab/VideoMMMU"
    if [[ ! -e "$d/.download_complete" ]]; then
        python3 "$root/scripts/video/fetch_videommmu.py" "$d" --workers 32
        python3 "$root/scripts/video/check_videommmu.py" "$d"
    fi
    unpack_zip "$d" videommmu '*.zip'
}

lvbench() {
    local d="$V/raw/lmms-lab/LVBench"
    [[ -e "$d/.download_complete" ]] || $dl lmms-lab/LVBench "$d" --repo-type dataset --workers 48 --chunk-mb 16
    unpack_zip "$d" lvbench '*.zip'
}

llavavideo() {
    local d="$V/raw/lmms-lab/LLaVA-Video-178K" out="$V/videos/llavavideo"
    [[ -e "$d/.download_complete" ]] || $dl lmms-lab/LLaVA-Video-178K "$d" --repo-type dataset --workers 48 \
        --chunk-mb 32 --include '2_3_m_academic_v0_1/*'
    mkdir -p "$out"
    for t in "$d"/2_3_m_academic_v0_1/*.tar.gz; do
        [[ -e "$t.unpacked" ]] && continue
        tar -xzf "$t" -C "$out" && touch "$t.unpacked"
    done
    log "llavavideo: $(find "$out" -name '*.mp4' | wc -l) videos"
}

for what in "${@:-videoholmes videommmu lvbench llavavideo}"; do
    for w in $what; do "$w"; done
done
log done
