#!/bin/bash
# HAF-Vul 第四阶段：完整模型与消融（用户裁决：先于基线队列执行）
# 等双模态完成后：6 配置 × 2 数据集 × 3 种子 = 36 次运行
LOG=/root/autodl-tmp/HAF-Vul/experiments/multimodal/queue.log
mkdir -p /root/autodl-tmp/HAF-Vul/experiments/multimodal
for i in $(seq 1 400); do
  if [ -f /root/autodl-tmp/HAF-Vul/experiments/bimodal/all.done ]; then
    break
  fi
  sleep 300
done
if [ ! -f /root/autodl-tmp/HAF-Vul/experiments/bimodal/all.done ]; then
  echo "TIMEOUT waiting bimodal" >> $LOG
  exit 1
fi
source /root/miniconda3/etc/profile.d/conda.sh
conda activate pdg_cnn
cd /root/autodl-tmp/HAF-Vul/preprocessing/source
for c in a3 a4 a5 a6 a7 full; do
  for d in devign reveal; do
    for s in 42 43 44; do
      echo "=== $(date '+%F %T') start $c $d seed$s ===" >> $LOG
      python train_multimodal.py --config $c --dataset $d --seed $s >> $LOG 2>&1
      echo "=== $(date '+%F %T') exit=$? $c $d seed$s ===" >> $LOG
    done
  done
done
echo "ALL MULTIMODAL DONE $(date '+%F %T')" >> $LOG
touch /root/autodl-tmp/HAF-Vul/experiments/multimodal/all.done
