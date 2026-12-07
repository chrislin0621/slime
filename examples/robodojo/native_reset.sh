#!/bin/bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=${RD_RUN:?}
slime=$(cd "$here/../.." && pwd)
home=${RD_HOME:?}
repo=$home/code/EmbodiedEvo
prefix=$home/envs/robodojo-isaac51
vendor=$repo/vendor/robodojo
localcfg=$repo/configs/dual-backend.local.d
kit=$prefix/lib/python3.11/site-packages/isaacsim/kit
assets=$home/data/robodojo-isaac51/Assets
native=${RD_NATIVE_TASKS:?}
src=$prefix/share/robodojo-extensions
source "$localcfg/load_rtx_compat.sh"
card=6
if [[ ${RD_PHASE:-two-card} == eight-card ]]; then
    [[ ${RL_PARALLEL_SLOT:-} =~ ^[0-7]$ && -s $root/native-train/eight-card/allocation.json ]]
    card=$RL_PARALLEL_SLOT
elif [[ ${RD_MANAGED_ROLLOUT:-} == 1 ]]; then
    [[ ${RL_PARALLEL_SLOT:-} =~ ^[0-3]$ ]]
    card=$((6 + RL_PARALLEL_SLOT % 2))
fi
load_dojo_rtx_compat "$card"
pci=$(nvidia-smi --id="$card" --query-gpu=pci.bus_id --format=csv,noheader | tr A-F a-f | sed 's/^00000000:/0000:/')
minor=$(awk '/^Device Minor:/ {print $NF}' "/proc/driver/nvidia/gpus/$pci/information")
test -c "/dev/dri/by-path/pci-$pci-render"
expected=$(awk -F ', ' -v card="$card" '$1 == card {print $2}' "$root/native-train/device-inventory.csv")
test "$(nvidia-smi --id="$card" --query-gpu=uuid --format=csv,noheader)" = "$expected"
if [[ ${RL_PARALLEL_SLOT:-} =~ ^[0-7]$ && ${RL_EPISODE:-} =~ ^e[0-9]{6}$ ]]; then
    python -B "$here/reset_capacity.py" "$card"
else
    test "$(nvidia-smi --id="$card" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000
fi
mounts=(--ro-bind "$assets" "$vendor/Assets" --dev /dev --tmpfs /dev/shm)
for leaf in tasks config; do mounts+=(--ro-bind "$native/$leaf" "$vendor/task/RoboDojo/$leaf"); done
for robot in x5 franka; do mounts+=(--ro-bind "$localcfg/robot-config/$robot.yml" "$vendor/Assets/Robots/$robot/curobo.yml"); done
for node in "/dev/nvidia$minor" /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset "/dev/dri/by-path/pci-$pci-card" "/dev/dri/by-path/pci-$pci-render"; do
    [[ -e $node ]] || continue
    node=$(readlink -f "$node"); mounts+=(--dev-bind "$node" "$node")
done
scratchroot=$root
if [[ ${RL_PARALLEL_SLOT:-} =~ ^[0-7]$ ]]; then scratchroot="$root/runtime-slot-$RL_PARALLEL_SLOT"; fi
mkdir -p "$scratchroot/native-home"
for leaf in cache data logs; do mkdir -p "$scratchroot/kit/$leaf"; mounts+=(--bind "$scratchroot/kit/$leaf" "$kit/$leaf"); done
pp=$slime:$repo:$vendor:$vendor/third_party/curobo
for leaf in "$vendor"/third_party/IsaacLab/source/isaaclab*; do pp+=:$leaf; done
[[ ${1:-} == session ]] || { echo "Expected session" >&2; exit 2; }
program=interactive_session.py
peer=(); peer_env=(); wrapper=(); bound=520
if [[ ${1:-reset} == session ]]; then
    program=interactive_session.py; bound=7200
    peer=(--ro-bind @PEER_DIR@ /tmp/worker --setenv EMBODIEDEVO_NUMERIC_PEER /tmp/worker/io.sock)
    peer_env=(EMBODIEDEVO_BWRAP="$localcfg/bwrap" EMBODIEDEVO_AGENT_PYTHON_ROOT="$repo/.venv-evo-numeric")
    wrapper=("$repo/.venv/bin/python" -B "$localcfg/worker_host.py")
fi
exec env -i RD_RUN="$root" RD_HOME="$home" HOME="$scratchroot/native-home" TEST_PCI="$pci" RL_EPISODE="${RL_EPISODE:-unset}" PYTHONPATH="$pp" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 LANG=C.UTF-8 OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MAX_JOBS=2 \
    EMBODIEDEVO_ROBODOJO_HEADLESS_CAMERA=1 EMBODIEDEVO_X5_GRIPPER=x5-effective-travel-v1 EMBODIEDEVO_ROBODOJO_RENDERER_BARRIER=1 EMBODIEDEVO_ROBODOJO_VIDEO_THREADS=2 \
    EMBODIEDEVO_ROBODOJO_KIT_ARGS="--ext-folder $src --/app/extensions/registryEnabled=false --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0 --/physics/updateToUsd=true --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera" \
    VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json PATH="$prefix/bin:$DOJO_ALLOCATION_COMPAT_ROOT/bin:/opt/conda/envs/ai/bin:/usr/bin:/bin" LD_LIBRARY_PATH="$prefix/lib:$prefix/lib/robodojo-render:$DOJO_GRAPHICS_LIBDIR" \
    "${peer_env[@]}" "${wrapper[@]}" "$localcfg/bwrap" --unshare-user --unshare-net --die-with-parent --new-session --ro-bind / / --tmpfs /tmp --bind "$root" "$root" "${mounts[@]}" "${peer[@]}" --chdir "$repo" -- \
    timeout --kill-after=20 "$bound" /bin/bash "$DOJO_ALLOCATION_COMPAT_ROOT/with-cap.sh" "$prefix/bin/python" -B -u "$here/$program"
