import argparse
import os
from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def list_image_files(folder: str) -> List[str]:
	exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
	files = []
	for name in os.listdir(folder):
		path = os.path.join(folder, name)
		if os.path.isfile(path) and os.path.splitext(name.lower())[1] in exts:
			files.append(name)
	return sorted(files)


class CrackDataset(Dataset):
	def __init__(self, image_dir: str, mask_dir: str, image_size: int = 512):
		self.image_dir = image_dir
		self.mask_dir = mask_dir
		self.image_files = list_image_files(image_dir)
		self.image_size = image_size

		self.to_tensor = transforms.ToTensor()
		self.resize_img = transforms.Resize((image_size, image_size), antialias=True)
		self.resize_mask = transforms.Resize(
			(image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST
		)

		missing = []
		for f in self.image_files:
			if not os.path.exists(os.path.join(mask_dir, f)):
				missing.append(f)
		if missing:
			sample = ", ".join(missing[:5])
			raise FileNotFoundError(
				f"mask_dir 缺少与 image 对应的标签文件，示例: {sample}"
			)

	def __len__(self) -> int:
		return len(self.image_files)

	def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
		name = self.image_files[idx]
		img_path = os.path.join(self.image_dir, name)
		mask_path = os.path.join(self.mask_dir, name)

		image = Image.open(img_path).convert("RGB")
		mask = Image.open(mask_path).convert("L")

		image = self.resize_img(image)
		mask = self.resize_mask(mask)

		image = self.to_tensor(image)
		mask = self.to_tensor(mask)

		# 将标签二值化到 0/1
		mask = (mask > 0.5).float()
		return image, mask


class DoubleConv(nn.Module):
	def __init__(self, in_ch: int, out_ch: int):
		super().__init__()
		self.block = nn.Sequential(
			nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
			nn.BatchNorm2d(out_ch),
			nn.ReLU(inplace=True),
			nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
			nn.BatchNorm2d(out_ch),
			nn.ReLU(inplace=True),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.block(x)


class UNet(nn.Module):
	def __init__(self, in_ch: int = 3, out_ch: int = 1, base_ch: int = 32):
		super().__init__()
		self.enc1 = DoubleConv(in_ch, base_ch)
		self.enc2 = DoubleConv(base_ch, base_ch * 2)
		self.enc3 = DoubleConv(base_ch * 2, base_ch * 4)
		self.enc4 = DoubleConv(base_ch * 4, base_ch * 8)
		self.pool = nn.MaxPool2d(2)

		self.bottleneck = DoubleConv(base_ch * 8, base_ch * 16)

		self.up4 = nn.ConvTranspose2d(base_ch * 16, base_ch * 8, kernel_size=2, stride=2)
		self.dec4 = DoubleConv(base_ch * 16, base_ch * 8)
		self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
		self.dec3 = DoubleConv(base_ch * 8, base_ch * 4)
		self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
		self.dec2 = DoubleConv(base_ch * 4, base_ch * 2)
		self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
		self.dec1 = DoubleConv(base_ch * 2, base_ch)

		self.head = nn.Conv2d(base_ch, out_ch, kernel_size=1)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		e1 = self.enc1(x)
		e2 = self.enc2(self.pool(e1))
		e3 = self.enc3(self.pool(e2))
		e4 = self.enc4(self.pool(e3))

		b = self.bottleneck(self.pool(e4))

		d4 = self.up4(b)
		d4 = self.dec4(torch.cat([d4, e4], dim=1))
		d3 = self.up3(d4)
		d3 = self.dec3(torch.cat([d3, e3], dim=1))
		d2 = self.up2(d3)
		d2 = self.dec2(torch.cat([d2, e2], dim=1))
		d1 = self.up1(d2)
		d1 = self.dec1(torch.cat([d1, e1], dim=1))

		return self.head(d1)


class BCEDiceLoss(nn.Module):
	def __init__(self):
		super().__init__()
		self.bce = nn.BCEWithLogitsLoss()

	def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
		bce = self.bce(logits, target)
		prob = torch.sigmoid(logits)

		smooth = 1.0
		inter = (prob * target).sum(dim=(2, 3))
		union = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
		dice = (2.0 * inter + smooth) / (union + smooth)
		dice_loss = 1.0 - dice.mean()
		return 0.5 * bce + 0.5 * dice_loss


def dice_score_from_logits(logits: torch.Tensor, target: torch.Tensor) -> float:
	pred = (torch.sigmoid(logits) > 0.5).float()
	smooth = 1.0
	inter = (pred * target).sum(dim=(2, 3))
	union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
	dice = (2.0 * inter + smooth) / (union + smooth)
	return float(dice.mean().item())


@dataclass
class TrainConfig:
	train_images: str
	train_masks: str
	val_images: str
	val_masks: str
	save_path: str
	image_size: int = 512
	batch_size: int = 4
	lr: float = 1e-3
	epochs: int = 30
	num_workers: int = 2


def train(cfg: TrainConfig) -> None:
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	train_ds = CrackDataset(cfg.train_images, cfg.train_masks, cfg.image_size)
	val_ds = CrackDataset(cfg.val_images, cfg.val_masks, cfg.image_size)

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

	model = UNet().to(device)
	criterion = BCEDiceLoss()
	optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

	best_dice = 0.0
	for epoch in range(1, cfg.epochs + 1):
		model.train()
		train_loss = 0.0

		for images, masks in train_loader:
			images = images.to(device, non_blocking=True)
			masks = masks.to(device, non_blocking=True)

			optimizer.zero_grad()
			logits = model(images)
			loss = criterion(logits, masks)
			loss.backward()
			optimizer.step()

			train_loss += loss.item() * images.size(0)

		train_loss /= len(train_ds)

		model.eval()
		val_loss = 0.0
		val_dice = 0.0
		with torch.no_grad():
			for images, masks in val_loader:
				images = images.to(device, non_blocking=True)
				masks = masks.to(device, non_blocking=True)

				logits = model(images)
				loss = criterion(logits, masks)
				val_loss += loss.item() * images.size(0)
				val_dice += dice_score_from_logits(logits, masks) * images.size(0)

		val_loss /= len(val_ds)
		val_dice /= len(val_ds)
		print(
			f"Epoch [{epoch:03d}/{cfg.epochs}] "
			f"train_loss={train_loss:.4f} "
			f"val_loss={val_loss:.4f} "
			f"val_dice={val_dice:.4f}"
		)

		if val_dice > best_dice:
			best_dice = val_dice
			os.makedirs(os.path.dirname(cfg.save_path) or ".", exist_ok=True)
			torch.save(model.state_dict(), cfg.save_path)
			print(f"[Save] best model -> {cfg.save_path} (dice={best_dice:.4f})")


def predict_single(model_path: str, image_path: str, out_path: str, image_size: int = 512) -> None:
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model = UNet().to(device)
	model.load_state_dict(torch.load(model_path, map_location=device))
	model.eval()

	image = Image.open(image_path).convert("RGB")
	resize = transforms.Resize((image_size, image_size), antialias=True)
	to_tensor = transforms.ToTensor()

	x = to_tensor(resize(image)).unsqueeze(0).to(device)

	with torch.no_grad():
		logits = model(x)
		pred = (torch.sigmoid(logits) > 0.5).float()

	mask = pred.squeeze(0).squeeze(0).cpu().numpy() * 255.0
	mask_img = Image.fromarray(mask.astype("uint8"), mode="L")
	mask_img.save(out_path)
	print(f"预测完成，保存到: {out_path}")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="512x512 裂缝识别（二值分割）")
	sub = parser.add_subparsers(dest="mode", required=True)

	train_parser = sub.add_parser("train", help="训练模型")
	train_parser.add_argument("--train-images", required=True)
	train_parser.add_argument("--train-masks", required=True)
	train_parser.add_argument("--val-images", required=True)
	train_parser.add_argument("--val-masks", required=True)
	train_parser.add_argument("--save-path", default="weights/crack_unet.pt")
	train_parser.add_argument("--image-size", type=int, default=512)
	train_parser.add_argument("--batch-size", type=int, default=4)
	train_parser.add_argument("--lr", type=float, default=1e-3)
	train_parser.add_argument("--epochs", type=int, default=30)
	train_parser.add_argument("--num-workers", type=int, default=2)

	pred_parser = sub.add_parser("predict", help="单张预测")
	pred_parser.add_argument("--model-path", required=True)
	pred_parser.add_argument("--image-path", required=True)
	pred_parser.add_argument("--out-path", default="pred_mask.png")
	pred_parser.add_argument("--image-size", type=int, default=512)

	return parser.parse_args()


def main() -> None:
	args = parse_args()
	if args.mode == "train":
		cfg = TrainConfig(
			train_images=args.train_images,
			train_masks=args.train_masks,
			val_images=args.val_images,
			val_masks=args.val_masks,
			save_path=args.save_path,
			image_size=args.image_size,
			batch_size=args.batch_size,
			lr=args.lr,
			epochs=args.epochs,
			num_workers=args.num_workers,
		)
		train(cfg)
	elif args.mode == "predict":
		predict_single(
			model_path=args.model_path,
			image_path=args.image_path,
			out_path=args.out_path,
			image_size=args.image_size,
		)


if __name__ == "__main__":
	main()
