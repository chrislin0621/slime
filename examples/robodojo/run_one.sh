#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
run=${RD_RUN:?}
name=${1:?episode}; seed=${2:?sampling seed}; rowfile=${3:?layout json}; endpoint=${4:-http://127.0.0.1:21749/generate}
[[ $name =~ ^e[0-9]{6}$ && $seed =~ ^[0-9]+$ ]]
if [[ $name =~ ^e00[0-9]{4}$ && -f $run/finish-current-probes ]]; then
  echo "Unstarted calibration episode $name released for native Slime"; exit 75
fi
if [[ -n ${RL_PARALLEL_SLOT:-} ]]; then
  if [[ ${RD_PHASE:-two-card} == eight-card ]]; then [[ $RL_PARALLEL_SLOT =~ ^[0-7]$ ]]; elif [[ ${RD_MANAGED_ROLLOUT:-} == 1 ]]; then [[ $RL_PARALLEL_SLOT =~ ^[0-3]$ ]]; else [[ $RL_PARALLEL_SLOT =~ ^[01]$ ]]; fi
  exec 9> "$run/slot-$RL_PARALLEL_SLOT.lock"
  flock -w 7500 9
fi
python -B - "$run/$name" "$rowfile" <<'PY'
import json,sys
from pathlib import Path
from examples.robodojo.episode_workspace import stage_episode
ep=Path(sys.argv[1]); row=json.loads(Path(sys.argv[2]).read_bytes()); ep.mkdir(mode=0o700)
stage_episode(row['task'], ep/'workspace'); (ep/'layout.json').write_text(json.dumps(row))
PY
RL_EPISODE="$name" bash "$here/native_reset.sh" session > "$run/$name/native.log" 2>&1 &
sim_pid=$!
trap 'kill -TERM "$sim_pid" 2>/dev/null || :; wait "$sim_pid" 2>/dev/null || :' EXIT
ready_timeout=300; if [[ ${RD_PHASE:-two-card} == eight-card ]]; then ready_timeout=430; fi
for (( attempt=0; attempt<ready_timeout; attempt++ )); do
  [[ -s $run/$name/ready.json ]] && break
  if ! kill -0 "$sim_pid" 2>/dev/null; then
    native_code=0; wait "$sim_pid" || native_code=$?
    trap - EXIT
    printf '{"native_returncode":%d,"phase":"before_ready"}\n' "$native_code" > "$run/$name/reset-exit.json"
    tail -12 "$run/$name/native.log"; exit 1
  fi
  sleep 1
done
[[ -s $run/$name/ready.json ]]
network=()
if [[ $endpoint == http://127.0.0.1:21851/generate ]]; then network=(bash "$here/in_private_net.sh"); fi
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "${network[@]}" "${RD_COLLECT_PYTHON:?}" -B -u "$here/collect_episode.py" "$name" --seed "$seed" --endpoint "$endpoint" > "$run/$name/collector.log" 2>&1
wait "$sim_pid"
trap - EXIT
