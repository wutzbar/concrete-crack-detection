import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

SPLIT_SEED = 42
OFFICIAL_SEEDS = [42, 0, 314, 3407, 180698]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SURFACE_SUBFOLDERS = {
    "D": ("CD", "UD"),
    "P": ("CP", "UP"),
    "W": ("CW", "UW"),
}


def scan_sdnet2018(data_root):
    root = Path(data_root)
    rows = []
    for surface in ("D", "P", "W"):
        cracked_dir, uncracked_dir = SURFACE_SUBFOLDERS[surface]
        for label, sub in ((0, cracked_dir), (1, uncracked_dir)):
            folder = root / surface / sub
            if not folder.is_dir():
                continue
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    rel = p.relative_to(root).as_posix()
                    rows.append({
                        "rel_path": rel,
                        "label": label,
                        "surface": surface,
                        "stratum": f"{surface}_{label}",
                    })
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No SDNET2018 images found under {root}")
    df = df.sort_values("rel_path").reset_index(drop=True)
    df.insert(0, "sample_id", np.arange(len(df), dtype=np.int64))
    return df


def build_stratified_splits(df, seed=SPLIT_SEED):
    train_val, test_df = train_test_split(
        df, test_size=0.10, random_state=seed, stratify=df["stratum"]
    )
    train_df, val_df = train_test_split(
        train_val, test_size=0.20, random_state=seed, stratify=train_val["stratum"]
    )
    return (
        train_df.sort_values("sample_id").reset_index(drop=True),
        val_df.sort_values("sample_id").reset_index(drop=True),
        test_df.sort_values("sample_id").reset_index(drop=True),
    )


def build_balanced_six_cell_split(train_df, seed=SPLIT_SEED):
    counts = train_df.groupby(["surface", "label"]).size()
    per_cell = int(counts.min())
    rng = np.random.default_rng(seed)
    parts = []
    for surface in ("D", "P", "W"):
        for label in (0, 1):
            cell = train_df[
                (train_df["surface"] == surface) & (train_df["label"] == label)
            ].sort_values("sample_id")
            idx = rng.choice(len(cell), size=per_cell, replace=False)
            parts.append(cell.iloc[np.sort(idx)])
    return pd.concat(parts, ignore_index=True).sort_values("sample_id").reset_index(drop=True)


def save_splits_atomic(splits_dir, train_df, val_df, test_df, balanced_train_df=None):
    out = Path(splits_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = [("train.csv", train_df), ("val.csv", val_df), ("test.csv", test_df)]
    if balanced_train_df is not None:
        items.append(("train_balanced.csv", balanced_train_df))
    for name, frame in items:
        dest = out / name
        tmp = out / f".{name}.tmp.{os.getpid()}"
        frame.to_csv(tmp, index=False)
        os.replace(tmp, dest)


def make_train_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomAdjustSharpness(2, 0.5),
        transforms.RandomAutocontrast(0.5),
        transforms.RandomGrayscale(0.5),
        transforms.RandomRotation(45),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def make_eval_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _sample_aug_seed(aug_seed, epoch, sample_id):
    digest = hashlib.sha256(f"{aug_seed}:{epoch}:{sample_id}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


class SDNETDataset(Dataset):
    def __init__(self, df, data_root, transform=None, aug_seed=None):
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.transform = transform
        self.aug_seed = aug_seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(self.data_root / row["rel_path"]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            if self.aug_seed is not None:
                # Seed per (aug_seed, epoch, sample_id) so augmentations stay identical across batch orders.
                s = _sample_aug_seed(self.aug_seed, self.epoch, int(row["sample_id"]))
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(s)
                    img = self.transform(img)
            else:
                img = self.transform(img)
        return img, int(row["label"])
