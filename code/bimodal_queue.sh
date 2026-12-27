#!/bin/bash
# HAF-Vul 第三阶段双模态：4 配置 × 2 数据集 × 3 种子 = 24 次运行，顺序执行
LOG=/root/autodl-tmp/HAF-Vul/experiments/bimodal/queue.log
mkdir -p /root/autodl-tmp/HAF-Vul/experiments/bimodal
source /root/miniconda3/etc/profile.d/conda.sh
conda activate pdg_cnn
cd /root/autodl-tmp/HAF-Vul/preprocessing/source
for c in tg_concat tg_ssca text_image graph_image; do
  for d in devign reveal; do
    for s in 42 43 44; do
      echo "=== $(date '+%F %T') start $c $d seed$s ===" >> $LOG
      python train_bimodal.py --config $c --dataset $d --seed $s >> $LOG 2>&1
      echo "=== $(date '+%F %T') exit=$? $c $d seed$s ===" >> $LOG
    done
  done
done
echo "ALL BIMODAL DONE $(date '+%F %T')" >> $LOG
touch /root/autodl-tmp/HAF-Vul/experiments/bimodal/all.done
