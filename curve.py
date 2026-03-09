import argparse
import csv
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from lr import UNet


def _to_float(v: str) -> float:
	return float(v.strip())


class NineCurveDataset(Dataset):
	"""CSV 格式: f1,f2,...,f9,label"""

	def __init__(self, csv_path: str):
		self.features: List[List[float]] = []
		self.labels: List[float] = []

		with open(csv_path, "r", newline="", encoding="utf-8") as f:
			reader = csv.DictReader(f)
			required = [f"f{i}" for i in range(1, 10)] + ["label"]
			if reader.fieldnames is None:
				raise ValueError("CSV 缺少表头")
			for name in required:
				if name not in reader.fieldnames:
					raise ValueError(f"CSV 缺少字段: {name}")

			for row in reader:
				feat = [_to_float(row[f"f{i}"]) for i in range(1, 10)]
				label = _to_float(row["label"])
				self.features.append(feat)
				self.labels.append(label)

		if not self.features:
			raise ValueError("CSV 中没有样本")

		x = np.asarray(self.features, dtype=np.float32)
		self.mean = x.mean(axis=0)
		self.std = x.std(axis=0)
		self.std[self.std < 1e-6] = 1.0

	def __len__(self) -> int:
		return len(self.features)

	def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
		x = np.asarray(self.features[idx], dtype=np.float32)
		x = (x - self.mean) / self.std
		y = np.float32(self.labels[idx])
		return torch.from_numpy(x), torch.tensor([y], dtype=torch.float32)


class NineCurveNet(nn.Module):
	def __init__(self, in_dim: int = 9):
		super().__init__()
		self.net = nn.Sequential(
			nn.Linear(in_dim, 64),
			nn.ReLU(inplace=True),
			nn.BatchNorm1d(64),
			nn.Dropout(0.2),
			nn.Linear(64, 32),
			nn.ReLU(inplace=True),
			nn.BatchNorm1d(32),
			nn.Dropout(0.2),
			nn.Linear(32, 1),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.net(x)


@dataclass
class CurveTrainConfig:
	train_csv: str
	val_csv: str
	save_path: str
	epochs: int = 100
	batch_size: int = 64
	lr: float = 1e-3
	num_workers: int = 0


def _binary_metrics(logits: torch.Tensor, label: torch.Tensor) -> Tuple[float, float]:
	prob = torch.sigmoid(logits)
	pred = (prob > 0.5).float()
	acc = (pred == label).float().mean().item()

	tp = ((pred == 1) & (label == 1)).sum().item()
	fp = ((pred == 1) & (label == 0)).sum().item()
	fn = ((pred == 0) & (label == 1)).sum().item()
	precision = tp / (tp + fp + 1e-6)
	recall = tp / (tp + fn + 1e-6)
	f1 = 2 * precision * recall / (precision + recall + 1e-6)
	return float(acc), float(f1)


def train_curve_model(cfg: CurveTrainConfig) -> None:
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	train_ds = NineCurveDataset(cfg.train_csv)
	val_ds = NineCurveDataset(cfg.val_csv)

	train_loader = DataLoader(
		train_ds,
		batch_size=cfg.batch_size,
		shuffle=True,
		num_workers=cfg.num_workers,
		pin_memory=torch.cuda.is_available(),
	)
	val_loader = DataLoader(
		val_ds,
		batch_size=cfg.batch_size,
		shuffle=False,
		num_workers=cfg.num_workers,
		pin_memory=torch.cuda.is_available(),
	)

	model = NineCurveNet().to(device)
	criterion = nn.BCEWithLogitsLoss()
	optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

	best_f1 = 0.0
	for epoch in range(1, cfg.epochs + 1):
		model.train()
		sum_loss = 0.0

		for x, y in train_loader:
			x = x.to(device, non_blocking=True)
			y = y.to(device, non_blocking=True)

			optimizer.zero_grad()
			logits = model(x)
			loss = criterion(logits, y)
			loss.backward()
			optimizer.step()
			sum_loss += loss.item() * x.size(0)

		train_loss = sum_loss / len(train_ds)

		model.eval()
		val_loss = 0.0
		val_acc = 0.0
		val_f1 = 0.0
		with torch.no_grad():
			for x, y in val_loader:
				x = x.to(device, non_blocking=True)
				y = y.to(device, non_blocking=True)
				logits = model(x)
				loss = criterion(logits, y)
				acc, f1 = _binary_metrics(logits, y)
				val_loss += loss.item() * x.size(0)
				val_acc += acc * x.size(0)
				val_f1 += f1 * x.size(0)

		val_loss /= len(val_ds)
		val_acc /= len(val_ds)
		val_f1 /= len(val_ds)

		print(
			f"Epoch [{epoch:03d}/{cfg.epochs}] "
			f"train_loss={train_loss:.4f} "
			f"val_loss={val_loss:.4f} "
			f"val_acc={val_acc:.4f} "
			f"val_f1={val_f1:.4f}"
		)

		if val_f1 > best_f1:
			best_f1 = val_f1
			os.makedirs(os.path.dirname(cfg.save_path) or ".", exist_ok=True)
			payload = {
				"model": model.state_dict(),
				"mean": train_ds.mean.tolist(),
				"std": train_ds.std.tolist(),
			}
			torch.save(payload, cfg.save_path)
			print(f"[Save] best curve model -> {cfg.save_path} (f1={best_f1:.4f})")


def _load_curve_model(model_path: str, device: torch.device) -> Tuple[NineCurveNet, np.ndarray, np.ndarray]:
	ckpt = torch.load(model_path, map_location=device)
	model = NineCurveNet().to(device)
	model.load_state_dict(ckpt["model"])
	model.eval()
	mean = np.asarray(ckpt["mean"], dtype=np.float32)
	std = np.asarray(ckpt["std"], dtype=np.float32)
	std[std < 1e-6] = 1.0
	return model, mean, std


def predict_curve_score(model_path: str, nine_values: Sequence[float]) -> float:
	if len(nine_values) != 9:
		raise ValueError("九项曲线必须提供 9 个数值")

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model, mean, std = _load_curve_model(model_path, device)

	x = np.asarray(nine_values, dtype=np.float32)
	x = (x - mean) / std
	tensor = torch.from_numpy(x).unsqueeze(0).to(device)
	with torch.no_grad():
		score = torch.sigmoid(model(tensor)).item()
	return float(score)


def predict_image_crack_score(
	image_model_path: str,
	image_path: str,
	image_size: int = 512,
) -> float:
	"""返回图像裂缝概率分数: 预测 mask 的均值。"""
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model = UNet().to(device)
	model.load_state_dict(torch.load(image_model_path, map_location=device))
	model.eval()

	image = Image.open(image_path).convert("RGB")
	resize = transforms.Resize((image_size, image_size), antialias=True)
	to_tensor = transforms.ToTensor()

	x = to_tensor(resize(image)).unsqueeze(0).to(device)
	with torch.no_grad():
		prob = torch.sigmoid(model(x))
		score = prob.mean().item()
	return float(score)


def fuse_scores(curve_score: float, image_score: float, alpha: float = 0.5) -> float:
	if not (0.0 <= alpha <= 1.0):
		raise ValueError("alpha 必须在 [0, 1] 区间")
	return alpha * image_score + (1.0 - alpha) * curve_score


def parse_nine_values(text: str) -> List[float]:
	parts = [p.strip() for p in text.split(",") if p.strip()]
	if len(parts) != 9:
		raise ValueError("--nine-values 需要 9 个逗号分隔数值")
	return [float(v) for v in parts]


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="九项曲线网络 + 图像裂缝融合")
	sub = parser.add_subparsers(dest="mode", required=True)

	train_p = sub.add_parser("train-curve", help="训练九项曲线网络")
	train_p.add_argument("--train-csv", required=True)
	train_p.add_argument("--val-csv", required=True)
	train_p.add_argument("--save-path", default="weights/curve_net.pt")
	train_p.add_argument("--epochs", type=int, default=100)
	train_p.add_argument("--batch-size", type=int, default=64)
	train_p.add_argument("--lr", type=float, default=1e-3)
	train_p.add_argument("--num-workers", type=int, default=0)

	curve_p = sub.add_parser("predict-curve", help="九项曲线单样本推理")
	curve_p.add_argument("--curve-model-path", required=True)
	curve_p.add_argument("--nine-values", required=True, help="逗号分隔的 9 个值")

	fuse_p = sub.add_parser("fuse", help="图像 + 曲线融合")
	fuse_p.add_argument("--curve-model-path", required=True)
	fuse_p.add_argument("--image-model-path", required=True)
	fuse_p.add_argument("--image-path", required=True)
	fuse_p.add_argument("--nine-values", required=True)
	fuse_p.add_argument("--alpha", type=float, default=0.5)
	fuse_p.add_argument("--image-size", type=int, default=512)
	fuse_p.add_argument("--threshold", type=float, default=0.5)

	return parser.parse_args()


def main() -> None:
	args = parse_args()

	if args.mode == "train-curve":
		cfg = CurveTrainConfig(
			train_csv=args.train_csv,
			val_csv=args.val_csv,
			save_path=args.save_path,
			epochs=args.epochs,
			batch_size=args.batch_size,
			lr=args.lr,
			num_workers=args.num_workers,
		)
		train_curve_model(cfg)
		return

	if args.mode == "predict-curve":
		nine_vals = parse_nine_values(args.nine_values)
		curve_score = predict_curve_score(args.curve_model_path, nine_vals)
		print(f"curve_score={curve_score:.6f}")
		return

	if args.mode == "fuse":
		nine_vals = parse_nine_values(args.nine_values)
		curve_score = predict_curve_score(args.curve_model_path, nine_vals)
		image_score = predict_image_crack_score(
			image_model_path=args.image_model_path,
			image_path=args.image_path,
			image_size=args.image_size,
		)
		fused_score = fuse_scores(curve_score, image_score, alpha=args.alpha)
		pred_label = int(fused_score >= args.threshold)

		print(f"curve_score={curve_score:.6f}")
		print(f"image_score={image_score:.6f}")
		print(f"fused_score={fused_score:.6f}")
		print(f"pred_label={pred_label} (threshold={args.threshold})")
		return


if __name__ == "__main__":
	main()
