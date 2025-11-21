# src/train.py
import argparse
import os
from pathlib import Path
import copy
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from sklearn.metrics import f1_score

from dataset import create_dataloaders, build_label_mapping, CXRDataset, CLASS_COLS
from model import create_model, count_parameters

import torchvision.transforms as T
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm


def compute_class_weights(data_dir, label_to_idx):
    """
    讀 train_data.csv，對每個 one-hot 欄位把 1 加總，
    得到每個類別的張數，算出 class weight。
    """
    train_csv = Path(data_dir) / "train_data.csv"
    df = pd.read_csv(train_csv)

    counts = []
    for cls in CLASS_COLS:
        counts.append(df[cls].sum())
    counts = np.array(counts, dtype="float32")
    print("Class counts (from one-hot):", counts)

    # 1 / count 當權重，再做個 normalize
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * len(CLASS_COLS)
    print("Class weights:", weights)

    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}", ncols=100)

    for imgs, labels in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

        preds = outputs.argmax(dim=1)
        all_preds.append(preds.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

        # 動態更新進度條資訊
        pbar.set_postfix({
            "loss": f"{loss.item():.4f}"
        })

    epoch_loss = running_loss / len(dataloader.dataset)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return epoch_loss, epoch_f1


def eval_one_epoch(model, dataloader, criterion, device, epoch):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(dataloader, desc=f"Val   Epoch {epoch}", ncols=100)

    with torch.no_grad():
        for imgs, labels in pbar:
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * imgs.size(0)

            preds = outputs.argmax(dim=1)
            all_preds.append(preds.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}"
            })

    epoch_loss = running_loss / len(dataloader.dataset)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return epoch_loss, epoch_f1


def generate_submission(model, data_dir, idx_to_label, device, out_csv):
    """
    加入 TTA (Test Time Augmentation) 的版本
    策略：預測 (原圖) + 預測 (水平翻轉圖)，然後取平均
    """
    data_dir = Path(data_dir)
    test_img_dir = data_dir / "test_images"
    test_csv_path = data_dir / "test_data.csv"

    if test_csv_path.exists():
        df_test = pd.read_csv(test_csv_path)
        filenames = df_test["new_filename"].tolist()
    else:
        filenames = sorted(os.listdir(test_img_dir))
        df_test = pd.DataFrame({"new_filename": filenames})

    # 基礎 Transform (不做翻轉，只做 Resize/Normalize)
    base_transform = T.Compose([
        T.Resize((224, 224)),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model.eval()
    preds = []
    pbar = tqdm(filenames, desc="Testing with TTA", ncols=100)

    with torch.no_grad():
        for name in pbar:
            img_path = test_img_dir / name
            img = Image.open(img_path).convert("RGB")
            
            # 1. 原始圖片 Tensor
            img_tensor = base_transform(img).unsqueeze(0).to(device)
            
            # 2. 翻轉圖片 Tensor (TTA)
            # 先水平翻轉 PIL Image，再過 Transform
            img_flip = T.functional.hflip(img)
            img_flip_tensor = base_transform(img_flip).unsqueeze(0).to(device)

            # 3. 取得兩次預測的 Logits
            output1 = model(img_tensor)
            output2 = model(img_flip_tensor)

            # 4. 平均 Logits (這比平均機率更穩定)
            avg_output = (output1 + output2) / 2.0
            
            pred_idx = avg_output.argmax(dim=1).item()
            preds.append(pred_idx)

    # ---- 輸出 CSV (與原本相同) ----
    CLASS_COLS = ["normal", "bacteria", "virus", "COVID-19"]
    rows = []
    for fname, idx in zip(filenames, preds):
        one_hot = [0, 0, 0, 0]
        one_hot[idx] = 1
        row = [fname] + one_hot
        rows.append(row)

    out_df = pd.DataFrame(rows, columns=["new_filename"] + CLASS_COLS)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"[Submission w/ TTA] Saved to {out_csv}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="resnet18")
    parser.add_argument("--data_dir", type=str, default="../data")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--aug", type=str, default="light") #for data aug

    # 這三個如果沒改，等一下會根據 model 名稱自動更新
    parser.add_argument("--save_path", type=str, default="../checkpoints/best_effnet_b0.pth")
    parser.add_argument("--log_dir", type=str, default="../logs")
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--do_test", action="store_true")
    parser.add_argument("--submission", type=str, default="../submission/submission.csv")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print(f"Using model: {args.model}")

    # 如果使用預設值，就幫你換成跟 model 綁定的檔名
    if args.save_path == "../checkpoints/best_effnet_b0.pth":
        args.save_path = f"../checkpoints/best_{args.model}.pth"
    if args.log_dir == "../logs":
        args.log_dir = f"../logs/{args.model}"
    if args.submission == "../submission/submission.csv":
        args.submission = f"../submission/{args.model}.csv"

    # ---- DataLoader ----
    train_loader, val_loader, label_to_idx, idx_to_label = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=4,
        img_size=224,
        aug_level=args.aug,    # ★ 新增
    )

    num_classes = len(label_to_idx)
    # 這裡改成把 model 名稱傳進去
    model = create_model(model_name=args.model, num_classes=num_classes, pretrained=True)
    model.to(device)
    print(f"Model parameters: {count_parameters(model)/1e6:.2f}M")

    # DataParallel
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel!")
        model = nn.DataParallel(model)

    print(f"Model parameters: {count_parameters(model)/1e6:.2f}M")


    class_weights = compute_class_weights(args.data_dir, label_to_idx).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    writer = SummaryWriter(log_dir=args.log_dir)

    best_f1 = 0.0
    best_state = copy.deepcopy(model.state_dict())

    if args.do_train:
        since = time.time()
        for epoch in range(args.epochs):
            print(f"\nEpoch {epoch+1}/{args.epochs}")
            print("-" * 30)

            train_loss, train_f1 = train_one_epoch(
                model, train_loader, criterion, optimizer, device, epoch
            )
            val_loss, val_f1 = eval_one_epoch(
                model, val_loader, criterion, device, epoch
            )
            scheduler.step()

            print(
                f"Train Loss: {train_loss:.4f}  F1: {train_f1:.4f} | "
                f"Val Loss: {val_loss:.4f}  F1: {val_f1:.4f}"
            )

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("F1/train", train_f1, epoch)
            writer.add_scalar("F1/val", val_f1, epoch)

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_state = copy.deepcopy(model.state_dict())
                Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, args.save_path)
                print(f"==> New best model saved! Val F1 = {best_f1:.4f}")

        time_elapsed = (time.time() - since) / 60
        print(f"Training finished in {time_elapsed:.1f} min, best Val F1 = {best_f1:.4f}")

    if args.do_test:
        if not os.path.exists(args.save_path):
            print(f"[Warning] {args.save_path} not found, use current model weights.")
        else:
            best_state = torch.load(args.save_path, map_location=device)
            # 如果是從 DataParallel 存的，key 會長成 "module.xxx"
            # 這裡自動把 "module." 拿掉，讓單卡模型也能吃
            if isinstance(best_state, dict) and any(k.startswith("module.") for k in best_state.keys()):
                from collections import OrderedDict
                new_state = OrderedDict()
                for k, v in best_state.items():
                    new_k = k.replace("module.", "", 1)
                    new_state[new_k] = v
                best_state = new_state
                print("Converted DataParallel checkpoint (removed 'module.' prefix).")

            model.load_state_dict(best_state)
            print(f"Loaded best model from {args.save_path}")


        generate_submission(
            model,
            data_dir=args.data_dir,
            idx_to_label=idx_to_label,
            device=device,
            out_csv=args.submission,
        )

    writer.close()


if __name__ == "__main__":
    main()
