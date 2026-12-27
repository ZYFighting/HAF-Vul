#!/bin/bash
# NO-CENT 补跑队列（rq23 中 nocent 全崩：config 未进 has_ssca/has_gate 白名单，已修）
LOG=/root/autodl-tmp/HAF-Vul/experiments/nocent_queue.log
PY=/root/miniconda3/envs/pdg_cnn/bin/python
BASE=/root/autodl-tmp/HAF-Vul
echo "=== $(date '+%F %T') nocent queue start ===" >> $LOG
cd $BASE/preprocessing/source
for d in devign libav chrome github; do
  for s in 42 43 44; do
    if [ -f $BASE/experiments/multimodal/$d/nocent_seed$s/test_metrics.json ]; then
      echo "SKIP $d s$s" >> $LOG
      continue
    fi
    echo "=== $(date '+%F %T') start $d seed$s ===" >> $LOG
    $PY train_multimodal.py --config nocent --dataset $d --seed $s >> $LOG 2>&1
    echo "=== $(date '+%F %T') exit=$? $d seed$s ===" >> $LOG
  done
done
echo "NOCENT DONE $(date '+%F %T')" >> $LOG
touch $BASE/experiments/nocent.done
