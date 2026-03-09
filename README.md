# 用于石油的相关深度学习任务
> 小组任务中要求的框架

## 0. 环境与依赖

建议 Python 3.10+。

```bash
pip install torch torchvision pillow numpy
```

## 1. 模型一：裂缝图像分割（`lr.py`）

任务类型: 二值分割（输入 `512x512`，输出裂缝 mask）

### 1.1 数据组织

训练和验证都要求图像与标签同名。

```text
data/
	train/
		images/
			001.png
		masks/
			001.png
	val/
		images/
			101.png
		masks/
			101.png
```

### 1.2 训练命令（完整参数）

```bash
python lr.py train \
	--train-images data/train/images \
	--train-masks data/train/masks \
	--val-images data/val/images \
	--val-masks data/val/masks \
	--save-path weights/crack_unet.pt \
	--image-size 512 \
	--batch-size 4 \
	--lr 1e-3 \
	--epochs 30 \
	--num-workers 2
```

### 1.3 调用命令：单张图预测

```bash
python lr.py predict \
	--model-path weights/crack_unet.pt \
	--image-path demo/test.png \
	--out-path demo/pred_mask.png \
	--image-size 512
```

## 2. 模型二：传统九项曲线网络（`curve.py`）

任务类型: 二分类（是否存在裂缝风险）

### 2.1 CSV 数据格式

字段必须为: `f1,f2,f3,f4,f5,f6,f7,f8,f9,label`

```csv
f1,f2,f3,f4,f5,f6,f7,f8,f9,label
0.2,1.1,3.5,2.2,0.8,1.6,0.4,2.9,1.0,1
0.1,0.9,3.0,2.0,0.7,1.5,0.3,2.8,0.9,0
```

### 2.2 训练命令（完整参数）

```bash
python curve.py train-curve \
	--train-csv data_curve/train.csv \
	--val-csv data_curve/val.csv \
	--save-path weights/curve_net.pt \
	--epochs 100 \
	--batch-size 64 \
	--lr 1e-3 \
	--num-workers 0
```

### 2.3 调用命令：九项曲线单样本预测

```bash
python curve.py predict-curve \
	--curve-model-path weights/curve_net.pt \
	--nine-values 0.2,1.1,3.5,2.2,0.8,1.6,0.4,2.9,1.0
```

说明:
- `--nine-values` 必须是 9 个逗号分隔数值，按 `f1` 到 `f9` 顺序。

## 3. 融合调用：图像模型 + 九项曲线模型

融合方式:

```text
fused_score = alpha * image_score + (1 - alpha) * curve_score
```

- `image_score`: 图像分割模型输出概率图的均值
- `curve_score`: 九项曲线模型输出概率

### 3.1 融合推理命令（完整参数）

```bash
python curve.py fuse \
	--curve-model-path weights/curve_net.pt \
	--image-model-path weights/crack_unet.pt \
	--image-path demo/test.png \
	--nine-values 0.2,1.1,3.5,2.2,0.8,1.6,0.4,2.9,1.0 \
	--alpha 0.5 \
	--threshold 0.5 \
	--image-size 512
```

输出:
- `curve_score`
- `image_score`
- `fused_score`
- `pred_label` (`fused_score >= threshold` 时为 `1`，否则为 `0`)

## 4. 一套完整流程（从训练到调用）

```bash
# 1) 训练图像分割模型
python lr.py train \
	--train-images data/train/images \
	--train-masks data/train/masks \
	--val-images data/val/images \
	--val-masks data/val/masks \
	--save-path weights/crack_unet.pt

# 2) 训练九项曲线模型
python curve.py train-curve \
	--train-csv data_curve/train.csv \
	--val-csv data_curve/val.csv \
	--save-path weights/curve_net.pt

# 3) 图像模型单独调用
python lr.py predict \
	--model-path weights/crack_unet.pt \
	--image-path demo/test.png \
	--out-path demo/pred_mask.png

# 4) 曲线模型单独调用
python curve.py predict-curve \
	--curve-model-path weights/curve_net.pt \
	--nine-values 0.2,1.1,3.5,2.2,0.8,1.6,0.4,2.9,1.0

# 5) 融合调用
python curve.py fuse \
	--curve-model-path weights/curve_net.pt \
	--image-model-path weights/crack_unet.pt \
	--image-path demo/test.png \
	--nine-values 0.2,1.1,3.5,2.2,0.8,1.6,0.4,2.9,1.0
```

