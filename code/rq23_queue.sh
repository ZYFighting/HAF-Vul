#!/bin/bash
# RQ2/RQ3 实验队列（2026-12-25）：等 ReGVD 与 UnixCoder 复现完成后启动。
# RQ3：单模态（text/graph/image）+ 双模态（tg_concat/tg_ssca/text_image/graph_image）
# RQ2：消融 a3-a7 + nocent（无中心性图像）——A1/A2 即双模态 tg_concat/tg_ssca。
# 全部 4 数据集 × 3 种子；已有结果自动跳过（Devign 单/双模态复用 v1）。
LOG=/root/autodl-tmp/HAF-Vul/experiments/rq23_queue.log
PY=/root/miniconda3/envs/pdg_cnn/bin/python
BASE=/root/autodl-tmp/HAF-Vul
for i in $(seq 1 2400); do
  if [ -f $BASE/experiments/regvd.done ] && [ -f $BASE/experiments/unixcoder.done ]; then
    break
  fi
  sleep 300
done
if [ ! -f $BASE/experiments/regvd.done ] || [ ! -f $BASE/experiments/unixcoder.done ]; then
  echo "TIMEOUT waiting regvd+unixcoder" >> $LOG
  exit 1
fi
echo "=== $(date '+%F %T') RQ2/RQ3 start ===" >> $LOG
cd $BASE/preprocessing/source

# NO-CENT 图像构建
for d in devign libav chrome github; do
  $PY build_images_nocent.py --dataset $d >> $LOG 2>&1
done

# RQ3 单模态
for d in devign libav chrome github; do
  for m in text graph image; do
    for s in 42 43 44; do
      echo "=== $(date '+%F %T') start unimodal $d $m seed$s ===" >> $LOG
      $PY train_unimodal.py --modality $m --dataset $d --seed $s >> $LOG 2>&1
    done
  done
done

# RQ3 双模态
for d in devign libav chrome github; do
  for c in tg_concat tg_ssca text_image graph_image; do
    for s in 42 43 44; do
      echo "=== $(date '+%F %T') start bimodal $d $c seed$s ===" >> $LOG
      $PY train_bimodal.py --config $c --dataset $d --seed $s >> $LOG 2>&1
    done
  done
done

# RQ2 消融
for d in devign libav chrome github; do
  for c in a3 a4 a5 a6 a7 nocent; do
    for s in 42 43 44; do
      echo "=== $(date '+%F %T') start ablation $d $c seed$s ===" >> $LOG
      $PY train_multimodal.py --config $c --dataset $d --seed $s >> $LOG 2>&1
    done
  done
done

echo "RQ23 DONE $(date '+%F %T')" >> $LOG
touch $BASE/experiments/rq23.done
