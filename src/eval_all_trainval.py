# src/eval_all_trainval.py

import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, classification_report
from torch.utils.data import DataLoader

from dataset import create_dataloaders, CLASS_COLS
from model import create_model


MODELS = [
    "resnet18",
    "efficientnet_b0",
    "efficientnet_b1",
    "efficientnet_b2",
    "efficientnet_b3",
    "convnext_tiny",
    "vit_base_patch16_224",
]


def compute_class_weights(data_dir):
    df = pd.read_csv(Path(data_dir) / "train_data.csv")
    counts = np.array([df[c].sum() for c in CLASS_COLS], dtype=float)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * len(CLASS_COLS)
    return torch.tensor(weights, dtype=torch.float32)


def eval_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_f1 = f1_score(
        all_labels, 
        all_preds, 
        average="macro", 
        zero_division=0
    )

    # ★ 每類別 f1
    class_f1 = f1_score(
        all_labels, 
        all_preds, 
        average=None,
        zero_division=0
    )

    # ★ 分類報告（印在 terminal）
    print("\n" + classification_report(all_labels, all_preds, target_names=CLASS_COLS, digits=4))

    return epoch_loss, epoch_f1, class_f1


def load_checkpoint(model_name, num_classes, ckpt_path, device):
    print(f"  → Load checkpoint: {ckpt_path}")

    model = create_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    state = torch.load(ckpt_path, map_location=device)

    # 處理 DataParallel 的 "module." prefix
    if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
        from collections import OrderedDict
        new_state = OrderedDict()
        for k, v in state.items():
            new_state[k.replace("module.", "", 1)] = v
        state = new_state
        print("  → Detected DP checkpoint. Cleaned 'module.' prefix.")

    model.load_state_dict(state)
    model.to(device)
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using:", device)

    data_dir = "../data"

    # 取得 train / val dataloader
    train_loader, val_loader, label_to_idx, idx_to_label = create_dataloaders(
        data_dir=data_dir,
        batch_size=32,
        num_workers=4,
        img_size=224,
    )
    num_classes = len(label_to_idx)

    class_weights = compute_class_weights(data_dir).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    results = []

    print("\n===== Evaluate ALL models on Train + Val =====\n")

    for model_name in MODELS:
        ckpt_path = Path("../checkpoints") / f"best_{model_name}.pth"
        if not ckpt_path.exists():
            print(f"[Skip] {model_name}: no checkpoint")
            continue

        print(f"\n[Model] {model_name}")

        model = load_checkpoint(model_name, num_classes, ckpt_path, device)

        # ---- Train set ----
        train_loss, train_f1, train_class_f1 = eval_epoch(model, train_loader, criterion, device)
        print(f"  Train Loss={train_loss:.4f}, Train F1={train_f1:.4f}")

        # ---- Val set ----
        val_loss, val_f1, val_class_f1 = eval_epoch(model, val_loader, criterion, device)
        print(f"  Val   Loss={val_loss:.4f}, Val   F1={val_f1:.4f}")

        results.append([
            model_name,
            train_loss, train_f1,
            val_loss,   val_f1,
            val_class_f1[0],  # normal
            val_class_f1[1],  # bacteria
            val_class_f1[2],  # virus
            val_class_f1[3],  # COVID
        ])

    # ---- Save results to CSV ----
    out_path = Path("../logs/full_summary_train_val_f1.csv")
    df = pd.DataFrame(
        results,
        columns=[
            "model",
            "train_loss", "train_f1",
            "val_loss", "val_f1",
            "f1_normal",
            "f1_bacteria",
            "f1_virus",
            "f1_covid",
        ]
    )
    df.to_csv(out_path, index=False)
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    main()
