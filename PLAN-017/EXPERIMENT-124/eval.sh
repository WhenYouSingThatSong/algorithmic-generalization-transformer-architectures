#!/usr/bin/env bash
set -euo pipefail
home=tmp/plan017-exp124-v2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
[[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == 6 ]]
export CUDA_VISIBLE_DEVICES=6
idle() {
    local stats pids
    stats=$(nvidia-smi -i 6 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    pids=$(nvidia-smi -i 6 --query-compute-apps=pid --format=csv,noheader)
    echo "GPU6 $stats PID $pids"
    [[ -z "$pids" && "${stats%,*}" -lt 100 && "${stats##* }" -eq 0 ]]
}
for seed in 2026 42 1234; do
    for arm in ordinary hold semantic; do test -s "$home/$seed-$arm/pair.json"; done
done
for seed in 2026 42 1234; do
    for arm in ordinary initial hold semantic; do
        folder=$home/eval-$seed-$arm
        if [[ -f $folder/done.json ]]; then continue; fi
        [[ ! -e $folder ]]
        idle
        date -Is
        echo "eval $seed $arm"
        python -Bu "$home/eval_pair.py" "$seed" "$arm" > "$folder.log" 2>&1 || { tail -20 "$folder.log"; exit 1; }
        tail -1 "$folder.log"
        sleep 3
    done
done
echo 'EVAL DONE'
