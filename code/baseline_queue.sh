#!/bin/bash
# HAF-Vul 同环境复现组基线：等第四阶段（完整模型与消融）完成后执行
# （用户裁决 2026-12-22 修订：GI → 主模型裁决 → 基线（devign/reveal）→ Libav 最后；3 基线 × 2 数据集 × 3 种子 = 18 次）
LOG=/root/autodl-tmp/HAF-Vul/experiments/baselines/queue.log
mkdir -p /root/autodl-tmp/HAF-Vul/experiments/baselines
# 等待第四阶段队列
for i in $(seq 1 600); do
  if [ -f /root/autodl-tmp/HAF-Vul/experiments/gihaf/all.done ]; then
    break
  fi
  sleep 300
done
if [ ! -f /root/autodl-tmp/HAF-Vul/experiments/gihaf/all.done ]; then
  echo "TIMEOUT waiting gihaf/all.done" >> $LOG
  exit 1
fi
source /root/miniconda3/etc/profile.d/conda.sh
conda activate pdg_cnn
cd /root/autodl-tmp/HAF-Vul/preprocessing/source
for bl in devign reveal vul_lmgnns; do
  for d in devign reveal; do
    for s in 42 43 44; do
      echo "=== $(date '+%F %T') start $bl $d seed$s ===" >> $LOG
      python train_baselines.py --baseline $bl --dataset $d --seed $s >> $LOG 2>&1
      echo "=== $(date '+%F %T') exit=$? $bl $d seed$s ===" >> $LOG
    done
  done
done
echo "ALL BASELINES DONE $(date '+%F %T')" >> $LOG
# 主模型 vs 基线对比（用户指示 2026-12-22：跑完后对比）
/root/miniconda3/envs/pdg_cnn/bin/python compare_models.py >> $LOG 2>&1
echo "COMPARISON DONE $(date '+%F %T')" >> $LOG
touch /root/autodl-tmp/HAF-Vul/experiments/baselines/all.done
