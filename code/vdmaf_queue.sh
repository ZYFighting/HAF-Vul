#!/bin/bash
# VDMAF 复现队列（protocol_step29_vdmaf.json，2026-12-26）
LOG=/root/autodl-tmp/HAF-Vul/experiments/vdmaf_queue.log
PY=/root/miniconda3/envs/pdg_cnn/bin/python
BASE=/root/autodl-tmp/HAF-Vul
echo "=== $(date '+%F %T') vdmaf queue start ===" >> $LOG
cd $BASE/preprocessing/source
for d in devign libav chrome github; do
  for s in 42 43 44; do
    if [ -f $BASE/experiments/vdmaf/$d/seed$s/test_metrics.json ]; then
      echo "SKIP $d s$s" >> $LOG
      continue
    fi
    echo "=== $(date '+%F %T') start $d seed$s ===" >> $LOG
    $PY train_vdmaf.py --dataset $d --seed $s >> $LOG 2>&1
    echo "=== $(date '+%F %T') exit=$? $d seed$s ===" >> $LOG
  done
done
echo "VDMAF DONE $(date '+%F %T')" >> $LOG
touch $BASE/experiments/vdmaf.done
