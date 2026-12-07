#!/usr/bin/env bash
set -euo pipefail
run=${RD_RUN:?}
read -r anchor inode host < "$run/private-network.id"
[[ $anchor =~ ^[0-9]+$ && $inode =~ ^[0-9]+$ && $host == "$(hostname)" && $(stat -Lc %i "/proc/$anchor/ns/net") == "$inode" && $(stat -Lc %i /proc/self/ns/net) != "$inode" ]]
exec nsenter --net="/proc/$anchor/ns/net" -- env RD_PRIVATE_NET=1 "$@"
