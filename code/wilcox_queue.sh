#!/bin/bash
# Wilcoxon 补充队列（protocol_step27_wilcoxon.json，2026-12-25）：
# 等 ReGVD+UnixCoder 完成后，为 HAF-Vul（Full）与 VulBERTa 各补种子 45、46
# （4 数据集），凑齐 5 次重复后跑双侧 Wilcoxon 符号秩检验。
LOG=/root/autodl-tmp/HAF-Vul/experiments/wilcox_queue.log
PY=/root/miniconda3/envs/pdg_cnn/bin/python
BASE=/root/autodl-tmp/HAF-Vul
echo "=== $(date '+%F %T') wilcoxon supplement start ===" >> $LOG
cd $BASE/preprocessing/source
for d in devign libav chrome github; do
  for s in 45 46; do
    echo "=== $(date '+%F %T') start full $d seed$s ===" >> $LOG
    $PY train_multimodal.py --config full --dataset $d --seed $s >> $LOG 2>&1
    echo "=== $(date '+%F %T') exit=$? full $d seed$s ===" >> $LOG
    echo "=== $(date '+%F %T') start vulberta $d seed$s ===" >> $LOG
    HF_ENDPOINT=https://hf-mirror.com $PY seq_finetune.py --model vulberta --dataset $d --seed $s --lr 2e-5 >> $LOG 2>&1
    echo "=== $(date '+%F %T') exit=$? vulberta $d seed$s ===" >> $LOG
  done
done
$PY wilcoxon_test.py >> $LOG 2>&1
echo "WILCOX DONE $(date '+%F %T')" >> $LOG
touch $BASE/experiments/wilcox.done
# 补充实验完成后，重启基线队列（跳过已完成 run）
cd $BASE/preprocessing/source
nohup setsid bash regvd_queue.sh </dev/null >/dev/null 2>&1 &
nohup setsid bash unixcoder_queue.sh </dev/null >/dev/null 2>&1 &
echo "baseline queues relaunched $(date '+%F %T')" >> $LOG
