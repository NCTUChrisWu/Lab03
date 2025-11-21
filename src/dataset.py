# src/dataset.py
from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import numpy as np
import cv2
import random  # 新增這個

CLASS_COLS = ["normal", "bacteria", "virus", "COVID-19"]

class CLAHETransform:
    """
    自定義 Transform: 針對 X-ray 增強局部對比度
    修改點：加入機率 p，讓它變成隨機觸發，避免過度改變所有圖片
    """
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8), p=0.5):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        self.p = p  # 觸發機率

    def __call__(self, img):
        # 1. 隨機決定要不要做
        if random.random() > self.p:
            return img

        # 2. 轉成 numpy
        img_np = np.array(img)
        
        # 3. 如果是 RGB，轉 Lab 做 L channel 增強 (這是正確的)
        # PIL 讀進來是 RGB，所以用 COLOR_RGB2LAB 是對的
        if len(img_np.shape) == 3:
            lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            l2 = self.clahe.apply(l)
            lab = cv2.merge((l2, a, b))
            img_np = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            img_np = self.clahe.apply(img_np)

        return Image.fromarray(img_np)

class CXRDataset(Dataset):
    # ... (這部分不用改，原本是對的) ...
    def __init__(self, df, img_dir, transform=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row["new_filename"]
        img_path = self.img_dir / img_name

        # 確保轉成 RGB
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        if self.is_test:
            return img, img_name

        one_hot = row[CLASS_COLS].values.astype("float32")
        label = one_hot.argmax()
        return img, label

def build_label_mapping():
    # ... (原本是對的) ...
    label_to_idx = {"normal": 0, "bacteria": 1, "virus": 2, "COVID-19": 3}
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    print("Label mapping:", label_to_idx)
    return label_to_idx, idx_to_label

def create_dataloaders(data_dir, batch_size=32, num_workers=4, img_size=224, aug_level="light"):
    # ... (路徑讀取部分不用改) ...
    data_dir = Path(data_dir)
    train_csv = data_dir / "train_data.csv"
    val_csv = data_dir / "val_data.csv"
    train_img_dir = data_dir / "train_images"
    val_img_dir = data_dir / "val_images"

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    label_to_idx, idx_to_label = build_label_mapping()

    # ---- Augmentation strategies ----
    if aug_level == "none":
        train_transform = T.Compose([
            # 移除 CLAHE，保持純淨的 baseline
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    elif aug_level == "light":
        train_transform = T.Compose([
            T.Resize((img_size + 32, img_size + 32)),
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    elif aug_level == "medium":
        train_transform = T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(10),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    elif aug_level == "strong":
        train_transform = T.Compose([
            # 1. 加入隨機 CLAHE (p=0.5, clip_limit 降為 2.0 以內比較安全)
            CLAHETransform(clip_limit=2.0, p=0.5), 

            # 2. Resize Crop
            T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(15),
            
            # 3. ColorJitter 稍微減弱一點，避免跟 CLAHE 打架
            T.ColorJitter(
                brightness=0.1,  # 原本 0.2
                contrast=0.1,    # 原本 0.2 (因為有 CLAHE 了)
                saturation=0.1, 
                hue=0.01
            ),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        raise ValueError(f"Unknown aug_level: {aug_level}")

    # ... (Val transform 和 DataLoader 部分不用改) ...
    val_transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = CXRDataset(train_df, img_dir=train_img_dir, transform=train_transform)
    val_dataset = CXRDataset(val_df, img_dir=val_img_dir, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, label_to_idx, idx_to_label