"""STL-10 dataset loader and multi-source condition extractor (Semantic + Structure + Color)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

STL10_CLASSES = (
    "airplane",
    "bird",
    "car",
    "cat",
    "deer",
    "dog",
    "horse",
    "monkey",
    "ship",
    "truck",
)

STL10_CLASSES_ZH = (
    "飞机",
    "鸟类",
    "汽车",
    "猫",
    "鹿",
    "狗",
    "马",
    "猴子",
    "轮船",
    "卡车",
)

NUM_CLASSES = len(STL10_CLASSES)


def _read_stl10_images(path: Path) -> np.ndarray:
    """Read STL-10 binary images -> (N, 3, 96, 96) uint8 in standard (H, W) orientation."""
    raw = np.fromfile(path, dtype=np.uint8)
    # STL-10 binary is column-major: (N, 3, 96, 96) transposed on (2, 3)
    imgs = raw.reshape(-1, 3, 96, 96).transpose(0, 1, 3, 2)
    return np.ascontiguousarray(imgs)


def _read_stl10_labels(path: Path) -> np.ndarray:
    """Read STL-10 binary labels -> (N,) int64 in 0..9."""
    return (np.fromfile(path, dtype=np.uint8).astype(np.int64) - 1)


def load_stl10_splits(
    data_dir: str | Path,
    img_size: int = 64,
    test_per_class: int = 300,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load all 13,000 labeled STL-10 images and create a stratified 10,000 train / 3,000 test split."""
    data_dir = Path(data_dir)
    npz_path = data_dir / f"stl10_{img_size}x{img_size}.npz"
    if npz_path.is_file():
        cached = np.load(npz_path)
        all_x = cached["images"]
        all_y = cached["labels"].astype(np.int64)
    else:
        root = data_dir / "stl10_binary"
        train_x = _read_stl10_images(root / "train_X.bin")
        train_y = _read_stl10_labels(root / "train_y.bin")
        test_x = _read_stl10_images(root / "test_X.bin")
        test_y = _read_stl10_labels(root / "test_y.bin")

        all_x = np.concatenate([train_x, test_x], axis=0)
        all_y = np.concatenate([train_y, test_y], axis=0)

        if img_size != 96:
            resized_chunks = []
            for i in range(0, len(all_x), 1000):
                chunk = torch.from_numpy(all_x[i : i + 1000]).float()
                chunk = F.interpolate(chunk, size=(img_size, img_size), mode="bilinear", align_corners=False)
                resized_chunks.append(chunk.clamp(0, 255).byte().numpy())
            all_x = np.concatenate(resized_chunks, axis=0)

    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for c in range(NUM_CLASSES):
        idx_c = np.where(all_y == c)[0]
        rng.shuffle(idx_c)
        te_idx.append(idx_c[:test_per_class])
        tr_idx.append(idx_c[test_per_class:])

    tr_idx = np.concatenate(tr_idx)
    te_idx = np.concatenate(te_idx)
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)

    return all_x[tr_idx], all_y[tr_idx], all_x[te_idx], all_y[te_idx]


def extract_multi_source_conditions(img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract multi-source visual conditions from an RGB image tensor in [-1, 1].

    Args:
        img: (B, 3, H, W) or (3, H, W) float tensor in [-1, 1].

    Returns:
        edge_map:  (..., 2, H, W) structural condition [sobel_mag, laplacian_detail] in [-1, 1]
        color_map: (..., 3, H, W) low-frequency spatial color layout in [-1, 1]
    """
    squeeze = False
    if img.ndim == 3:
        img = img.unsqueeze(0)
        squeeze = True

    device, dtype = img.device, img.dtype
    img01 = (img + 1.0) * 0.5  # [0, 1]
    gray = 0.299 * img01[:, 0:1] + 0.587 * img01[:, 1:2] + 0.114 * img01[:, 2:3]

    # Sobel X & Y kernels for structural contour magnitude
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device, dtype=dtype).view(1, 1, 3, 3)
    klap = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], device=device, dtype=dtype).view(1, 1, 3, 3)

    gray_pad = F.pad(gray, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(gray_pad, kx)
    gy = F.conv2d(gray_pad, ky)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
    # Normalize per-image to [0, 1] then [-1, 1]
    mag_max = mag.amax(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    mag_norm = (mag / mag_max).clamp(0.0, 1.0) * 2.0 - 1.0

    lap = F.conv2d(gray_pad, klap).abs()
    lap_max = lap.amax(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    lap_norm = (lap / lap_max).clamp(0.0, 1.0) * 2.0 - 1.0

    edge_map = torch.cat([mag_norm, lap_norm], dim=1)

    # Low-frequency spatial color palette: downsample to 8x8 then smooth bilinear upsample
    H, W = img.shape[2], img.shape[3]
    color_low = F.adaptive_avg_pool2d(img, (8, 8))
    color_map = F.interpolate(color_low, size=(H, W), mode="bilinear", align_corners=False)

    if squeeze:
        return edge_map.squeeze(0), color_map.squeeze(0)
    return edge_map, color_map


class STL10MultiSourceDataset(Dataset):
    """Returns (image [-1,1], edge_cond [-1,1], color_cond [-1,1], class_label)."""

    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        super().__init__()
        self.images = images_uint8  # (N, 3, H, W) uint8
        self.labels = labels.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = torch.from_numpy(self.images[idx].copy()).float() / 127.5 - 1.0  # [-1, 1]
        if self.augment and np.random.rand() < 0.5:
            img = torch.flip(img, dims=[2])
        edge_map, color_map = extract_multi_source_conditions(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, edge_map, color_map, label
