import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from .dataset import SDNETDataset, make_eval_transform, make_train_transform
from .model import build_mobilenet_v3, load_or_create_init_weights, seed_everything
from .samplers import REGIMES, ExplicitOrderSampler


def _worker_init(worker_id):
    base = torch.initial_seed() % (2**32)
    np.random.seed(base + worker_id)


def evaluate_model(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    total_n = 0
    probs_list = []
    targets_list = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            bs = y.size(0)
            total_loss += loss.item() * bs
            total_n += bs
            probs = torch.softmax(logits, dim=1)[:, 0].cpu().numpy()
            probs_list.append(probs)
            targets_list.append(y.cpu().numpy())

    probs_cracked = np.concatenate(probs_list)
    y_true = np.concatenate(targets_list)
    y_pred = np.where(probs_cracked >= 0.5, 0, 1)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    auc = roc_auc_score((y_true == 0).astype(int), probs_cracked)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "loss": total_loss / total_n,
        "accuracy_pct": float(accuracy_score(y_true, y_pred) * 100.0),
        "weighted_f1_pct": float(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0),
        "macro_f1_pct": float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0),
        "roc_auc": float(auc),
        "confusion_matrix": cm,
        "per_class": {
            "cracked": {
                "precision_pct": float(prec[0] * 100.0),
                "recall_pct": float(rec[0] * 100.0),
                "f1_pct": float(f1[0] * 100.0),
            },
            "uncracked": {
                "precision_pct": float(prec[1] * 100.0),
                "recall_pct": float(rec[1] * 100.0),
                "f1_pct": float(f1[1] * 100.0),
            },
        },
        "probs_cracked": probs_cracked,
        "y_true": y_true,
    }


def evaluate_by_surface(test_df, probs_cracked):
    results = {}
    for surf in ("W", "P", "D"):
        mask = (test_df["surface"] == surf).to_numpy()
        y_true = test_df.loc[mask, "label"].to_numpy()
        p = probs_cracked[mask]
        y_pred = np.where(p >= 0.5, 0, 1)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1], zero_division=0
        )
        results[surf] = {
            "n": int(mask.sum()),
            "weighted_f1_pct": float(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0),
            "cracked_precision_pct": float(prec[0] * 100.0),
            "cracked_recall_pct": float(rec[0] * 100.0),
            "cracked_f1_pct": float(f1[0] * 100.0),
            "roc_auc": float(roc_auc_score((y_true == 0).astype(int), p)),
        }
    return results


def train_one_seed(
    regime_name,
    seed,
    train_df,
    val_df,
    test_df,
    data_root,
    out_dir,
    init_dir,
    epochs=50,
    batch_size=256,
    num_workers=2,
):
    spec = REGIMES[regime_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(seed)
    model = build_mobilenet_v3().to(device)
    model.load_state_dict(load_or_create_init_weights(seed, init_dir))

    train_ds = SDNETDataset(train_df, data_root, transform=make_train_transform(), aug_seed=seed)
    val_ds = SDNETDataset(val_df, data_root, transform=make_eval_transform())
    test_ds = SDNETDataset(test_df, data_root, transform=make_eval_transform())

    sampler = ExplicitOrderSampler(train_df, regime_name, seed=seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_worker_init,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        betas=(0.851436, 0.999689),
        amsgrad=True,
        weight_decay=0.0,
    )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=1, factor=0.5, min_lr=1e-6
        )
        if spec["decay"]
        else None
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / f"best_{regime_name}_seed{seed}.pt"

    history = []
    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        train_ds.set_epoch(epoch)
        sampler.set_epoch(epoch)

        model.train()
        running_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            bs = y.size(0)
            running_loss += loss.item() * bs
            seen += bs

        train_loss = running_loss / seen
        val_res = evaluate_model(model, val_loader, device, criterion)
        lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            scheduler.step(val_res["loss"])

        if val_res["loss"] < best_val_loss:
            best_val_loss = val_res["loss"]
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

        history.append({
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "val_loss": val_res["loss"],
            "val_weighted_f1_pct": val_res["weighted_f1_pct"],
            "val_cracked_f1_pct": val_res["per_class"]["cracked"]["f1_pct"],
            "val_roc_auc": val_res["roc_auc"],
        })

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_res = evaluate_model(model, test_loader, device, criterion)
    surface_res = evaluate_by_surface(test_df, test_res.pop("probs_cracked"))
    test_res.pop("y_true")

    pd.DataFrame(history).to_csv(out_path / f"{regime_name}_seed{seed}_history.csv", index=False)
    summary = {
        "regime": regime_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_metrics": test_res,
        "surface_metrics": surface_res,
    }
    with open(out_path / f"{regime_name}_seed{seed}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
