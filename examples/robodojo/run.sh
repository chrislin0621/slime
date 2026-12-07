#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export RD_PHASE=eight-card RD_HOME="${RD_HOME:-/mnt/workspace/users/linxiao}"
case "${1:-check}" in
  check) exec python -B -m examples.robodojo.prepare --check;;
  prepare|train) : "${RD_RUN:?set an absolute, new short run path}" "${RD_MODEL:?set a local HF checkpoint}"; RD_MODEL=$(realpath -e "$RD_MODEL"); export RD_MODEL;;
  curve) : "${RD_RUN:?}"; shift; exec python -B -m examples.robodojo.v1_reward_curve "$@";;
  *) echo 'Usage: bash run.sh {check|prepare|train|curve [--watch]}' >&2; exit 2;;
esac
if [[ $1 == prepare ]]; then exec python -B -m examples.robodojo.prepare; fi
export RD_IMAGE_ROOT="${RD_IMAGE_ROOT:-/dev/shm/linxiao-slime-0847-rootfs}"
export RD_NATIVE_TASKS="${RD_NATIVE_TASKS:-$RD_HOME/code/EmbodiedEvo/runs/202612040753_qwen372_five_pass8/dev210-authority/pinned-native/task/RoboDojo}"
export RD_COLLECT_PYTHON="${RD_COLLECT_PYTHON:-/mnt/workspace/users/xianglonghe/envs/h200_captioner_sglang_0519_20261127_side_v2/bin/python}"
exec python -B -m examples.robodojo.start
