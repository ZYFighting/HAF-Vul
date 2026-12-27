# HAF-Vul

基于分层跨模态交互与自适应特征融合的函数级漏洞检测方法。

## 目录结构

```
code/           模型、训练与评估脚本
protocols/      实验预登记协议（protocol_step*.json）
data/manifests/ 四个数据集的函数级清单（sample_id、split、label、source_code）
```

## 环境

- Python 3.10，PyTorch 2.8（CUDA 12.8），Transformers 4.40.2，gensim，scikit-learn，torch-geometric
- Joern 4.0.399（CPG 生成）
- 硬件：RTX 5090 32GB

## 数据

| 数据集 | 训练 | 验证 | 测试 |
|---|---|---|---|
| Devign | 21762 | 2723 | 2716 |
| Libav | 2988 | 81 | 80 |
| Chrome | 3868 | 483 | 486 |
| GitHub | 5080 | 525 | 507 |

清单文件每行为一个函数：`{"dataset", "split", "sample_id", "label", "source_code"}`。
CPG 由 `build_graphs.py` 调用 Joern 生成；三通道图像由 `build_images_vulcnn.py`、
`build_images_nocent.py` 生成；Sent2Vec 词向量由 `build_w2v.py` 训练（仅训练集语料）。

## 模型

- 主模型：`hafvul_model.py`（SSCA + SAGF），训练入口 `train_multimodal.py --config full`
- 消融：`train_multimodal.py --config a3|a4|a5|a6|a7|nocent|noimg`
- 单/双模态：`train_unimodal.py`、`train_bimodal.py`
- 序列基线：`seq_finetune.py`（VulBERTa/CodeBERT/UnixCoder/CodeT5+）
- 图与图像基线：`train_regvd.py`、`train_vulgai.py`、`train_vulcnn.py`
- 外部复现：`train_vgdetector.py`（VGDetector）、`train_vdmaf.py`（VDMAF）

## 训练与评估

统一协议：验证集 AP 选择检查点；分类阈值按验证集 F1 最高（次准确率）选取，
逐模型逐种子独立；测试集报告 AP/Precision/F1/MCC。全部实验 3 种子（42/43/44），
显著性补充实验 5 种子（42-46）。

```bash
python train_multimodal.py --config full --dataset devign --seed 42
python seq_finetune.py --model vulberta --dataset devign --seed 42 --lr 2e-5
python wilcoxon_test.py
```

## 协议

`protocols/` 记录了各实验步骤的预登记内容，含预登记偏离与审计结果。

## 引用

论文见 HAF-Vul/（投稿中）。
 (HAF-Vul: 模型、训练与评估代码、数据集清单与实验协议)

