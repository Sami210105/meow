#!/usr/bin/env bash
set -euo pipefail
if (( $# < 1 )); then echo 'Usage: bash run.sh /absolute/ssd/path/asr200 [--coshe] [--local /absolute/path/extra.jsonl]' >&2;exit 2;fi
[[ "$1" == /* ]] || { echo 'Use an absolute destination path.';exit 2; }
out=$1
[[ -d "$(dirname "$out")" ]] || { echo 'Check that the SSD is mounted and its parent directory exists.';exit 2; }
df -h "$(dirname "$out")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
shift
root=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$root"
if [[ -z "${HF_TOKEN:-}" && -t 0 ]];then
 read -rs -p 'HF read token for IndicVoices (Enter to skip gated sources for now): ' HF_TOKEN
 echo
 export HF_TOKEN
fi
uv run --group research python research/audio/data/acquisition/build.py "$out" "$@"
uv run --group research python research/audio/data/validation/verify.py "$out"
uv run --group research python research/audio/data/preprocessing/mix.py "$out" --ratio 1:1
