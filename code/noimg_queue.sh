#!/bin/bash
# NO-IMG 补充队列（审稿意见 P0-E2，protocol_step28 附录，2026-12-26）：
# 完整模型移除图像分支：SSCA -> v_con -> 分类（无图像、无 SAGF）。
# 等 rq23 消融队列结束后启动，4 数据集 × 3 种子，已有结果跳过。
LOG=/root/autodl-tmp/HAF-Vul/experiments/noimg_queue.log
PY=/root/miniconda3/envs/pdg_cnn/bin/python
BASE=/root/autodl-tmp/HAF-Vul
while [ ! -f $BASE/experiments/rq23.done ]; do sleep 300; done
echo "=== $(date '+%F %T') noimg queue start ===" >> $LOG
cd $BASE/preprocessing/source
for d in devign libav chrome github; do
  for s in 42 43 44; do
    if [ -f $BASE/experiments/multimodal/$d/noimg_seed$s/test_metrics.json ]; then
      echo "SKIP $d s$s" >> $LOG
      continue
    fi
    echo "=== $(date '+%F %T') start $d seed$s ===" >> $LOG
    $PY train_multimodal.py --config noimg --dataset $d --seed $s >> $LOG 2>&1
    echo "=== $(date '+%F %T') exit=$? $d seed$s ===" >> $LOG
  done
done
echo "NOIMG DONE $(date '+%F %T')" >> $LOG
touch $BASE/experiments/noimg.done
