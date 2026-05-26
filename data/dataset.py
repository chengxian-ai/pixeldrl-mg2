"""Generic medical-image segmentation dataset.

Loads image/mask pairs from a flat directory layout:
    root/
        images/   *.png | *.jpg | *.nii.gz
        masks/    *.png | *.jpg | *.nii.gz   (filenames must match images)

For NIfTI we lazy-import nibabel; for PNG/JPG we use torchvision/PIL.
For very large 3D volumes the dataset will iterate per slice (axial).

The dataset is intentionally simple and battle-tested over what people actually
have on disk. For the smoke test we use the synthetic dataset instead.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torch.utils.data.distributed import DistributedSampler

from .synthetic import SyntheticShapesDataset
from .transforms import EvalTransform, TrainTransform


_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
_NII_EXT = (".nii", ".nii.gz")


def _list_files(root: Path) -> List[Path]:
    out: List[Path] = []
    for p in sorted(root.rglob("*")):
        n = p.name.lower()
        if n.endswith(_IMG_EXT) or n.endswith(_NII_EXT):
            out.append(p)
    return out


def _read_image_2d(path: Path) -> torch.Tensor:
    """Read a 2D image to a CHW float tensor in [0, 1]."""
    name = path.name.lower()
    if name.endswith(_NII_EXT):
        try:
            import nibabel as nib  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("NIfTI files require nibabel. pip install nibabel.") from e
        arr = nib.load(str(path)).get_fdata()
        # For a 3D vol, take axial slices on demand — here we just return all
        # slices stacked along the batch dim; the dataset will index them.
        if arr.ndim == 3:
            t = torch.from_numpy(arr.astype("float32")).permute(2, 0, 1)  # [Z, H, W]
            return t.unsqueeze(1)  # [Z, 1, H, W]
        elif arr.ndim == 2:
            return torch.from_numpy(arr.astype("float32"))[None]  # [1, H, W]
        else:
            raise ValueError(f"Unsupported NIfTI rank: {arr.ndim}")
    # PNG/JPG path
    from PIL import Image
    img = Image.open(path).convert("L")
    import numpy as np
    arr = np.asarray(img, dtype="float32") / 255.0
    return torch.from_numpy(arr)[None]  # [1, H, W]


class MedicalSegDataset(Dataset):
    def __init__(self, root: str, transform: Optional[Callable] = None,
                 in_channels: int = 1):
        root = Path(root)
        img_dir = root / "images"
        msk_dir = root / "masks"
        if not img_dir.is_dir() or not msk_dir.is_dir():
            raise FileNotFoundError(
                f"Expected '{img_dir}' and '{msk_dir}' directories.")
        img_paths = _list_files(img_dir)
        msk_paths = _list_files(msk_dir)
        if len(img_paths) != len(msk_paths):
            raise ValueError("images / masks counts mismatch.")

        # Expand 3D NIfTI to per-slice index pairs.
        self._index: List[Tuple[Path, Path, Optional[int]]] = []
        for ip, mp in zip(img_paths, msk_paths):
            if ip.name.lower().endswith(_NII_EXT):
                vol = _read_image_2d(ip)
                for z in range(vol.shape[0]):
                    self._index.append((ip, mp, z))
            else:
                self._index.append((ip, mp, None))
        self.transform = transform
        self.in_channels = in_channels

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int):
        ip, mp, z = self._index[idx]
        img = _read_image_2d(ip)
        msk = _read_image_2d(mp)
        if z is not None:
            img = img[z]      # [1, H, W]
            msk = msk[z]
        msk = (msk > 0.5).float()
        if self.in_channels == 3:
            img = img.repeat(3, 1, 1)
        if self.transform is not None:
            img, msk = self.transform(img, msk)
        return img, msk


# ---- builders --------------------------------------------------------------


def _make_dataset(cfg) -> Tuple[Dataset, Dataset, Dataset]:
    if cfg["data"]["dataset"] == "synthetic":
        n = cfg["data"].get("synthetic", {}).get("n_samples", 200)
        size = cfg["data"]["image_size"]
        ds = SyntheticShapesDataset(n_samples=n, image_size=size,
                                    in_channels=cfg["data"]["in_channels"])
        n_train = max(1, int(n * cfg["data"]["train_split"]))
        n_val = max(1, int(n * cfg["data"]["val_split"]))
        n_test = max(1, n - n_train - n_val)
        # Top up if rounding ate samples.
        deficit = n - (n_train + n_val + n_test)
        n_train += deficit
        gen = torch.Generator().manual_seed(cfg["experiment"]["seed"])
        return random_split(ds, [n_train, n_val, n_test], generator=gen)

    # Real medical dataset.
    size = cfg["data"]["image_size"]
    train_tf = TrainTransform(size) if cfg["data"].get("augment", True) else EvalTransform(size)
    eval_tf = EvalTransform(size)
    full = MedicalSegDataset(cfg["data"]["root"], transform=None,
                             in_channels=cfg["data"]["in_channels"])
    n = len(full)
    n_train = max(1, int(n * cfg["data"]["train_split"]))
    n_val = max(1, int(n * cfg["data"]["val_split"]))
    n_test = max(1, n - n_train - n_val)
    deficit = n - (n_train + n_val + n_test)
    n_train += deficit
    gen = torch.Generator().manual_seed(cfg["experiment"]["seed"])
    train_ds, val_ds, test_ds = random_split(full, [n_train, n_val, n_test],
                                             generator=gen)
    # Attach transforms via wrappers.
    return (_WithTransform(train_ds, train_tf),
            _WithTransform(val_ds, eval_tf),
            _WithTransform(test_ds, eval_tf))


class _WithTransform(Dataset):
    def __init__(self, base: Dataset, tf):
        self.base = base
        self.tf = tf

    def __len__(self): return len(self.base)

    def __getitem__(self, i):
        img, msk = self.base[i]
        return self.tf(img, msk)


def build_dataloaders(cfg, distributed: bool = False) -> Tuple[Any, Any, Any]:
    train_ds, val_ds, test_ds = _make_dataset(cfg)
    bs = cfg["data"]["batch_size"]
    nw = cfg["data"]["num_workers"]

    train_sampler = DistributedSampler(train_ds, shuffle=True) if distributed else None
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=nw,
        pin_memory=cfg["data"]["pin_memory"],
        persistent_workers=cfg["data"]["persistent_workers"] and nw > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False, num_workers=nw,
        pin_memory=cfg["data"]["pin_memory"],
        persistent_workers=cfg["data"]["persistent_workers"] and nw > 0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=bs, shuffle=False, num_workers=nw,
        pin_memory=cfg["data"]["pin_memory"],
        persistent_workers=cfg["data"]["persistent_workers"] and nw > 0,
    )
    return train_loader, val_loader, test_loader
