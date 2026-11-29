#!/bin/bash
# Run formal test evaluation on idle GPUs. Does not touch other users' processes.
set -u
EXP=/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures/bfs_2x2_v1
PY=/data/cuiyuehan/conda/envs/clrs-new/bin/python
OUT=$EXP/reports/formal_test_v1/raw
mkdir -p "$OUT"
GPU="$1"
STAGES="$2"
shift 2
cd "$EXP"
for name in "$@"; do
  dest="$OUT/$name"
  if [ "$STAGES" = "trajectory" ] && [ -f "$dest/n128_loops.json" ]; then
    echo "skip $name"
    continue
  fi
  if [ "$STAGES" = "recovery" ] && [ -f "$dest/recovery_n128.json" ]; then
    echo "skip $name"
    continue
  fi
  echo "start $name on gpu $GPU"
  CUDA_VISIBLE_DEVICES="$GPU" JAX_PLATFORMS=cpu \
    "$PY" -u "$EXP/analysis/formal_test_v1/evaluate_one.py" \
    --run "$EXP/runs/$name" --out "$dest" --device cuda --stages $STAGES \
    > "$OUT/${name}.log" 2>&1
  status=$?
  echo "finish $name status $status"
  if [ "$status" -ne 0 ]; then
    echo "FAILED $name" | tee "$dest/FAILED"
    exit "$status"
  fi
done
echo "QUEUE_DONE gpu $GPU"
