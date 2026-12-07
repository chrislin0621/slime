#!/usr/bin/env bash
set -euo pipefail
run=${RD_RUN:?}
if [[ ${1:-} != setup ]]; then exec unshare --net bash "$0" setup; fi
exec 8>"$run/private-network.lock"; flock -n 8
ip link set lo up
ip link add rd0 type dummy
ip addr add 192.0.2.41/32 dev rd0
ip link set rd0 up
ip route add default dev rd0 src 192.0.2.41
printf '%s %s %s\n' "$BASHPID" "$(stat -Lc %i /proc/self/ns/net)" "$(hostname)" > "$run/private-network.tmp"
mv "$run/private-network.tmp" "$run/private-network.id"
printf '127.0.0.1 localhost\n192.0.2.41 %s\n' "$(hostname)" > "$run/private-network.hosts"
exec sleep infinity
