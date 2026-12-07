#!/usr/bin/env bash
set -euo pipefail
if [[ ${!#} == train && ${RD_MEMORY_SCOPED:-} != 1 ]]; then
  here=$(cd "$(dirname "$0")" && pwd)
  exec env RD_MEMORY_SCOPED=1 python -B "$here/limited_train.py" bash "$0" "$@"
fi
if [[ ${RD_TRAIN_NS:-} != private ]]; then
  exec unshare --mount --propagation private --pid --fork --kill-child env RD_TRAIN_NS=private bash "$0" "$@"
fi
root=${RD_IMAGE_ROOT:?}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
run=${RD_RUN:?}
phase=${RD_PHASE:?}; [[ $phase == eight-card ]]
mask=0,1,2,3,4,5,6,7; gpu_nodes=(/dev/nvidia{0..7})
model=${RD_MODEL:?}
[[ -x $root/opt/sglang/bin/python && -f $root/root/Megatron-LM/megatron/core/__init__.py ]]
bind() {
  mkdir -p "$root$1"; mount --bind "$1" "$root$1"
  if [[ ${2:-} == ro ]]; then mount -o remount,bind,ro "$root$1"; fi
}
bind "$repo" ro
bind "$model" ro
bind "$run"
if [[ ${RD_PRIVATE_NET:-} == 1 ]]; then mount --bind "$run/private-network.hosts" "$root/etc/hosts"; fi
mount -t proc proc "$root/proc"
bind /sys ro
mount -t tmpfs -o mode=0755,size=1m tmpfs "$root/dev"
for node in /dev/null /dev/zero /dev/random /dev/urandom /dev/full /dev/tty /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools "${gpu_nodes[@]}"; do
  [[ -c $node ]]; touch "$root$node"; mount --bind "$node" "$root$node"
done
ln -s /proc/self/fd "$root/dev/fd"; ln -s /proc/self/fd/0 "$root/dev/stdin"; ln -s /proc/self/fd/1 "$root/dev/stdout"; ln -s /proc/self/fd/2 "$root/dev/stderr"
mkdir -p "$root/dev/shm"; mount -t tmpfs -o size=32g,mode=1777 tmpfs "$root/dev/shm"
driver="$root/usr/local/nvidia/lib64"; mkdir -p "$driver"; mount -t tmpfs -o mode=0755,size=1m tmpfs "$driver"
for library in /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/lib/x86_64-linux-gnu/libnvidia*.so* /usr/lib/x86_64-linux-gnu/libnvcuvid.so*; do
  [[ -f $library ]] || continue
  target="$driver/$(basename "$library")"; touch "$target"; mount --bind "$(readlink -f "$library")" "$target"
done
mkdir -p "$root/usr/local/nvidia/bin"; touch "$root/usr/local/nvidia/bin/nvidia-smi"; mount --bind /usr/bin/nvidia-smi "$root/usr/local/nvidia/bin/nvidia-smi"
cd "$root"
exec chroot . /usr/bin/env -i HOME=/root LANG=C.UTF-8 RD_RUN="$run" RD_MODEL="$model" RD_PHASE="$phase" \
  PATH=/opt/sglang/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  LD_LIBRARY_PATH=/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
  PYTHONPATH="$repo:/root/Megatron-LM" \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$mask" \
  CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_HOME=/usr/local/cuda HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  WANDB_MODE=offline RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 "$@"
