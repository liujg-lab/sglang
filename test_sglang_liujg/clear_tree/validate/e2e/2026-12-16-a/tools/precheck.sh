#!/usr/bin/env bash
# Idle check for 2026-12-16-a. Draft is a local CUDA card; Target is two CUDA cards.
# Does not record tunnel identity; execute.py stores that separately.
set -euo pipefail
role=${1:?role}
case "$role" in draft|target) ;; *) exit 2 ;; esac
if [[ $role == draft ]]; then
  listeners=$(ss -H -ltn 'sport = :30001 or sport = :30029' || true)
  [[ -z $listeners ]] || exit 4
  nvidia-smi -i 0 --query-gpu=index,memory.used --format=csv,noheader,nounits \
    | awk -F, '$1==0 && $2+0<500 {print "gpu",$1,"memory_mib",$2; found=1} END {exit !found}'
  nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader \
    | awk 'NF {print; busy=1} END {exit busy}'
else
  listeners=$(ss -H -ltn 'sport = :30000' || true)
  [[ -z $listeners ]] || exit 4
  for index in 0 1; do
    nvidia-smi -i "$index" --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F, -v want="$index" '$1==want && $2+0<500 {print "gpu",$1,"memory_mib",$2; found=1} END {exit !found}'
    nvidia-smi -i "$index" --query-compute-apps=pid --format=csv,noheader \
      | awk 'NF {print; busy=1} END {exit busy}'
  done
  ssh_n=$(ps -eo args= | awk 'index($0, "ssh -N") && $0 !~ /awk/ {n++} END {print n+0}')
  echo "ssh_n_count $ssh_n"
fi
ps -eo pid=,sid=,stat=,comm=,args= | awk '$3 !~ /^Z/ && $4 !~ /^(awk|bash|sh|sshd|ssh|timeout|docker)$/ && ($4 ~ /^sglang::/ || $0 ~ /[s]glang\.launch_server/) {print "live_service_pid",$1,"sid",$2; busy=1} END {exit busy}'
echo "${role}_ports_and_service_precheck OK"
