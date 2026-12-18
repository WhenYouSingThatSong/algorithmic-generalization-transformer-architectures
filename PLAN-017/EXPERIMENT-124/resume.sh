#!/usr/bin/env bash
# Only resume completed units. A partial artifact or runtime error requires manual review.
set -euo pipefail
home=tmp/plan017-exp124-v2
[[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == 6 ]]
limit=$((SECONDS+7200))
for stage in train eval; do
    while :; do
        if [[ $SECONDS -ge $limit ]]; then exit 75; fi
        if [[ "$(nvidia-smi -i 6 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)" != "1, 0" || -n "$(nvidia-smi -i 6 --query-compute-apps=pid --format=csv,noheader)" ]]; then
            echo "waiting $stage $(date -Is)"
            sleep 30
            continue
        fi
        status=0
        bash "$home/$stage.sh" || status=$?
        if [[ $status == 0 ]]; then break; fi
        if [[ $stage == train ]]; then
            for f in "$home"/[0-9]*.log; do test -f "${f%.log}/pair.json" || exit 1; done
        else
            for f in "$home"/eval-*.log; do
                if [[ -f $f ]]; then test -f "${f%.log}/done.json" || exit 1; fi
            done
        fi
        sleep 30
    done
done
python -B "$home/archive.py" collect
