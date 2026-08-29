# PSFDet

基于 D-FINE 的双流 RGB-红外（RGB-IR）车辆检测模型，面向无人机航拍场景。

> **开源说明**：本仓库目前仅公开 **Baseline (Add) 融合**的源代码实现与对应配置文件，用于验证双流基线框架。模型的核心融合组件（如 SCAF 等）及完整训练权重，将在论文被接收后一并公开。敬请谅解。

## 环境依赖

```bash
pip install -r requirements.txt
```

推荐：PyTorch ≥ 2.1.0，CUDA ≥ 11.8，单卡 RTX 4090 及以上。

## 数据集

训练前请将数据集放置到 `datasets/` 目录下：

```
datasets/
├── DroneVehicle/            # RGB: trainimg/, IR: trainimgr/, 标注: trainlabel/
├── vedai_dataset/           # VEDAI 双流数据集（RGB/IR）
└── FLIR/                    # 对齐版 FLIR（JPEGImages/ + align_train.txt）
```

## 训练

本仓库提供三种数据集的 **Add（Baseline）** 训练配置。

### DroneVehicle

```bash
python train_dual.py -c configs/dfine/dfine_s_dronevehicle_dual.yml
```

### VEDAI

```bash
python train_dual.py -c configs/dfine/dfine_s_vedai_dual_add.yml
```

### FLIR

```bash
python train_dual.py -c configs/dfine/dfine_s_flir_dual_add.yml
```

## 验证

```bash
python val_dual.py -c <配置文件> -r <权重路径>
```

## 目录结构

```
PSFDet/
├── configs/            # 训练配置（add 基线 + 数据集配置）
├── src/                # D-FINE 模型框架（双流骨干 / 编码器 / 解码器）
├── train.py / train_dual.py   # 训练入口（双流）
├── val.py / val_dual.py       # 验证入口（双流）
└── requirements.txt
```

## 引用

若本工作对您有帮助，请引用（论文接收后更新 BibTeX）。

## License

Apache 2.0（见 `LICENSE`）。
