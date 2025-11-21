# src/eval_single_model.py

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix
)

from dataset import create_dataloaders, CLASS_COLS
from model import create_model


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
    epoch_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    # print classification report
    print("\nClassification report:")
    print(classification_report(all_labels, all_preds, target_names=CLASS_COLS, digits=4))

    print("\nConfusion matrix:")
    print(confusion_matrix(all_labels, all_preds))

    return epoch_loss, epoch_f1


def load_checkpoint(model_name, num_classes, ckpt_path, device):
    print(f"→ Loading checkpoint: {ckpt_path}")

    model = create_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    state = torch.load(ckpt_path, map_location=device)

    # Handle DataParallel checkpoint
    if any(k.startswith("module.") for k in state.keys()):
        print("→ Detected DataParallel checkpoint. Removing 'module.' prefix.")
        from collections import OrderedDict
        new_state = OrderedDict()
        for k, v in state.items():
            new_state[k.replace("module.", "", 1)] = v
        state = new_state

    model.load_state_dict(state)
    model.to(device)

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="../data")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, default=224)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # dataloaders
    train_loader, val_loader, label_to_idx, idx_to_label = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=4,
        img_size=args.img_size,
    )
    num_classes = len(label_to_idx)

    # class weights
    class_weights = compute_class_weights(args.data_dir).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # load model
    model = load_checkpoint(
        model_name=args.model,
        num_classes=num_classes,
        ckpt_path=args.ckpt,
        device=device
    )

    print("\n===== Evaluating TRAIN =====")
    train_loss, train_f1 = eval_epoch(model, train_loader, criterion, device)
    print(f"Train Loss={train_loss:.4f}, Train F1={train_f1:.4f}")

    print("\n===== Evaluating VAL =====")
    val_loss, val_f1 = eval_epoch(model, val_loader, criterion, device)
    print(f"Val Loss={val_loss:.4f}, Val F1={val_f1:.4f}")


if __name__ == "__main__":
    main()
