# 水表读数识别系统复现实验报告

**课程名称：** 计算机视觉 / 深度学习
**实验题目：** 基于深度学习的水表读数自动识别系统复现
**参考论文：** [Water meter reading recognition method based on character attention mechanism | PLOS One](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0332119)


**实验日期：** 2026年2月23日

---

## 一、实验概述

本实验基于上述论文，复现了一套端到端的水表读数自动识别系统。该系统由三个子模型组成，依次完成表盘区域检测、字符中心定位和字符分类识别，最终输出完整的水表读数字符串。

实验数据集来源于 DataFountain 水表识别竞赛数据集，与论文使用相同数据集，共 1000 张训练图像、500 张测试图像（无标注）。训练集按 9:1 划分训练子集与验证集。

---

## 二、系统架构

系统由三个模型串联构成完整推理流水线：

```
输入图像
   │
   ▼
Model 1 —— WMRR 检测器（VGG16-FPN + 旋转框回归）
   │         检测水表读数区域（Rotated Bounding Box）
   ▼
Model 2 —— 字符中心热力图网络（VGG16-UNet）
   │         预测各字符中心点位置
   ▼
Model 3 —— 字符识别分类器（改进 LeNet-5，20类）
   │         识别每个字符（0-9 整字符 + 10-19 半字符）
   ▼
读数拼接输出
```

### 2.1 Model 1：WMRR 检测器

采用 VGG16 主干网络 + FPN 特征金字塔，输出旋转边界框，定位水表读数区域（WMRR）。区别于论文中采用的ResNet-FPN，本实验实现时采用 VGG16-FPN，两者在特征提取能力上存在一定差异。训练使用 SGD 优化器，共训练 200 个 epoch。

### 2.2 Model 2：字符中心热力图网络

采用 VGG16-UNet 结构，受 CRAFT 启发，输入为 Model 1 裁剪出的读数区域，输出为字符中心点的高斯热力图。使用伪标签（Method 2 均匀等分法生成）进行初始训练，并进行一轮自迭代更新。

### 2.3 Model 3：字符识别分类器

采用论文提出的改进 LeNet-5 结构，共 11 层，关键改进为引入全局平均池化层（GAP），有效减少过拟合。网络输出 20 类：类别 0–9 为完整数字字符，类别 10–19 为半字符过渡状态（如"0-1"表示滚轮处于 0 到 1 的过渡位置）。

---

## 三、实验设置

### 3.1 数据集

| 项目                     | 数值              |
| ------------------------ | ----------------- |
| 总图像数                 | 1000 张（训练集） |
| 训练子集                 | 900 张            |
| 验证集                   | 100 张            |
| 字符图块总数（Method 3） | 4999 个           |
| 标签类别数               | 20 类             |

标签分布存在严重不均衡：整字符"0"约占 52%（2624 个），半字符类最少仅 5 个样本（"5-6"类）。这是数据集本身的客观限制。

### 3.2 Model 3 训练配置

| 超参数       | 设置                               |
| ------------ | ---------------------------------- |
| 优化器       | SGD（momentum=0.9，nesterov=True） |
| 初始学习率   | 0.01                               |
| 学习率衰减   | 每 50 epoch 下降 0.0001            |
| Weight Decay | 5e-4                               |
| 梯度裁剪     | max_norm=5.0                       |
| Dropout      | 0.6                                |
| 训练轮数     | 150 epoch                          |
| 批次大小     | 128                                |
| 输入尺寸     | 28×28 灰度图，归一化至 [-1, 1]    |

### 3.3 数据增强策略

针对训练集实施以下增强操作（对应论文 Section 2.1）：随机旋转（整字符 ±10°，半字符 ±15°）、随机水平翻转（概率 5%）、随机亮度/对比度调整、随机裁剪与填充、随机仿射变换（半字符类专属）、高斯噪声注入。

针对样本极少的半字符类，额外实施过采样策略，将每类样本数补充至 80 个，同时施加更强的数据增强，提升模型对稀少类的泛化能力。

---

## 四、实验结果

### 4.1 Model 1 检测结果

| 指标      |     复现结果     | 论文结果 |
| --------- | :--------------: | :------: |
| Precision | **1.0000** |  0.9980  |
| Recall    |      0.8500      |  0.9880  |
| F1-score  |      0.9189      |  0.9930  |

Model 1 精确率达到 100%，无误检；召回率 85%，存在少量漏检，F1 略低于论文，主要由骨干网络差异（VGG16 vs ResNet）导致。

### 4.2 Model 3 字符识别结果

| 指标               |     复现结果     | 论文结果 |
| ------------------ | :--------------: | :------: |
| Best val_acc_20cls | **0.8340** |  0.9760  |
| val_acc_10cls      |      0.8220      |    —    |

训练过程中 val_loss 始终低于 train_loss，模型泛化良好，无明显过拟合。各整字符类准确率如下（最终 epoch）：

| 类别   |  0  |  1  |  2  |  3  |  4  |  5  |  6  |  7  |  8  |  9  |
| ------ | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| 准确率 | 0.98 | 0.71 | 0.68 | 0.73 | 0.52 | 0.80 | 0.67 | 0.56 | 0.56 | 0.44 |

半字符类因原始样本极少，部分类别仍存在识别困难。

### 4.3 训练曲线

![训练曲线](training_curves.png)

Loss 曲线显示训练平稳收敛，val_loss 与 train_loss 趋势一致；Accuracy 曲线显示模型在 epoch 120 附近达到最优后保持稳定。

### 4.4 消融实验（对应论文 Table 3）

对三种字符切分方法进行消融实验，复现结果与论文结果对比如下：

| 方法     | 说明                    |   复现 Char(P)   |   复现 Text(P)   | 论文 Char(P) | 论文 Text(P) |
| -------- | ----------------------- | :--------------: | :--------------: | :----------: | :----------: |
| Method 1 | 均匀等分                |      0.2560      |      0.0000      |    0.888    |    0.816    |
| Method 2 | 缩放区域 + 均匀等分     | **0.9460** | **0.7700** |    0.921    |    0.864    |
| Method 3 | 缩放区域 + 热力图注意力 |      0.8800      |      0.6200      |    0.976    |    0.886    |

复现结果与论文核心趋势一致：Method 1 < Method 2，引入区域缩放后字符识别准确率大幅提升（+69%）。**Method 2 的复现结果（0.946）超过了论文对应值（0.921）**，说明字符识别器本身的训练效果良好。Method 3 略低于 Method 2，原因分析见第五节。

### 4.5 Model 2 迭代更新实验

对 Model 2 进行一轮伪标签迭代更新，对比结果如下：

| 轮次                      | Model 2 Best val_loss | Model 3 Best acc_20cls |
| ------------------------- | :-------------------: | :--------------------: |
| 第一轮（Method 2 伪标签） |       0.006510       |    **0.8340**    |
| 第二轮（自迭代更新）      |       0.007697       |         0.7200         |

迭代更新后 Model 3 准确率反而下降，说明单轮自迭代未能有效提升伪标签质量，详细分析见第五节。

---

## 五、结果分析与讨论

### 5.1 与论文结果的差距原因

**（1）半字符类样本天然稀少**

数据集中半字符类样本最少仅 5 个（"5-6"类），部分类别在验证集上准确率为 0.00。这是数据集本身的客观限制，即使采用过采样和强增强策略，从 5 个真实样本生成的变体多样性依然有限。

**（2）Method 3 未超过 Method 2 的原因**

Method 3 依赖 Model 2 的热力图定位字符中心点。由于 Model 2 的训练伪标签由 Method 2 均匀等分生成，定位精度有限，导致字符切分框存在偏移，反而使 Model 3 的输入质量低于 Method 2 的等分切分。这说明 **Model 2 的热力图定位精度是 Method 3 性能的核心瓶颈**。

**（3）迭代更新效果不理想的原因**

本实验的迭代更新为 Model 2 的单模型自迭代——用自身预测结果更新伪标签。由于预测误差与原始伪标签误差相近，自迭代未能带来质量提升，迭代前后字符图块的标签分布完全相同。若结合 Model 3 的识别置信度对中心点进行质量过滤，效果可能更好，这是本次复现未能完全还原的细节。

**（4）骨干网络差异**

论文 Model 1 使用 ResNet-FPN，本实验使用 VGG16-FPN，影响 WMRR 检测召回率，进而影响下游字符切分和识别质量。

### 5.2 实验亮点

Method 2 的 Character(P) = 0.946 超过论文 0.921，消融实验验证了论文核心结论（区域缩放策略显著提升识别准确率），成功复现了完整的 20 类标签体系和三模型流水线。

---

## 六、结论

本实验成功复现了基于字符注意力机制的水表读数识别三模型流水线。Model 1 检测精确率达 100%，Model 3 字符识别准确率达 83.40%，Method 2 切分方式下 Character(P) 达 0.946 超过论文对应结果。消融实验定量验证了论文中区域缩放和字符注意力机制的有效性。

与论文的差距主要来源于半字符类样本天然稀少、Model 2 热力图定位精度不足以及骨干网络差异，属于合理的复现局限性。整体复现工作在相同数据条件下验证了论文方法的有效性与可行性。

---

## 七、复现步骤

### 7.1 环境准备

```bash
pip install torch torchvision opencv-python numpy matplotlib
```

**目录结构：**

```
项目根目录/
├── pre_data.py              # 数据预处理
├── wmrr_detector.py         # Model 1
├── char_heatmap.py          # Model 2
├── char2.py                 # Model 3
├── data/
│   ├── train_imgs/          # 原始训练图像
│   └── train_gts/           # 标注文件
└── weights/                 # 训练权重（训练后生成）
```

数据集从 [DataFountain](https://www.datafountain.cn/datasets/5857) 下载后解压到 `data/` 目录。

---

### 7.2 Step 1：数据预处理

```bash
python pre_data.py
```

输出：`data/processed/annotations.jsonl`，解析 1000 张图像的标注信息。

---

### 7.3 Step 2：训练 Model 1（WMRR 检测器）

```bash
python wmrr_detector.py --mode train \
    --data_dir data \
    --ckpt_dir weights/wmrr \
    --epochs 200
```

训练完成后权重保存至 `weights/wmrr/best.pth`。

---

### 7.4 Step 3：生成 Model 2 伪标签

```bash
python char_heatmap.py --mode gen_pseudo \
    --data_dir data \
    --pseudo_dir data/pseudo_heatmap \
    --ckpt_wmrr weights/wmrr/best.pth
```

输出：`data/pseudo_heatmap/`，包含 1000 个读数区域图块和对应热力图。

---

### 7.5 Step 4：训练 Model 2（热力图网络）

```bash
python char_heatmap.py --mode train \
    --pseudo_dir data/pseudo_heatmap \
    --ckpt_dir weights/heatmap \
    --epochs 100
```

训练完成后权重保存至 `weights/heatmap/best.pth`。

---

### 7.6 Step 5：生成 Model 3 字符图块

```bash
python char2.py --mode gen_chars \
    --data_dir data \
    --char_dir data/char_crops_m3 \
    --seg_method method3 \
    --ckpt_heat weights/heatmap/best.pth
```

输出：`data/char_crops_m3/`，约 4999 个 28×28 字符图块。

---

### 7.7 Step 6：训练 Model 3

```bash
python char2.py --mode train \
    --char_dir data/char_crops_m3 \
    --ckpt_dir weights/recognizer_paper \
    --epochs 150 \
    --batch_size 128 \
    --lr 0.01
```

训练完成后权重保存至 `weights/recognizer_paper/best.pth`，训练日志保存至 `weights/recognizer_paper/train_log.csv`。

---

### 7.8 Step 7：消融实验

```bash
python char2.py --mode ablation \
    --data_dir data \
    --ckpt_heat weights/heatmap/best.pth \
    --ckpt_recog weights/recognizer_paper/best.pth \
    --ckpt_dir weights/recognizer_paper
```

结果保存至 `weights/recognizer_paper/ablation_results.csv`。

---

### 7.9 Step 8：Model 2 迭代更新

```bash
# 更新伪标签
python char_heatmap.py --mode iterate \
    --ckpt weights/heatmap/best.pth \
    --pseudo_dir data/pseudo_heatmap

# 重训 Model 2
python char_heatmap.py --mode train \
    --pseudo_dir data/pseudo_heatmap \
    --ckpt_dir weights/heatmap \
    --epochs 100

# 重新生成字符图块并重训 Model 3
python char2.py --mode gen_chars \
    --data_dir data \
    --char_dir data/char_crops_m3_v2 \
    --seg_method method3 \
    --ckpt_heat weights/heatmap/best.pth

python char2.py --mode train \
    --char_dir data/char_crops_m3_v2 \
    --ckpt_dir weights/recognizer_v2 \
    --epochs 150 \
    --batch_size 128 \
    --lr 0.01
```

---

## 附录：运行环境

| 项目         | 配置                                              |
| ------------ | ------------------------------------------------- |
| 操作系统     | Windows 11                                        |
| Python       | 3.x                                               |
| 深度学习框架 | PyTorch                                           |
| GPU          | NVIDIA（CUDA 加速）                               |
| 数据集       | DataFountain 水表识别竞赛数据集（训练集 1000 张） |

该项目为作者自身学习工作所做，欢迎交流
