import os
import random
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as T

# ==============================
# 1. 設定與參數
# ==============================
DATA_DIR = Path("../data/train_images")   # 你的圖片來源
OUTPUT_DIR = Path("aug_check")            # 輸出資料夾
IMG_SIZE = 224                            # 模擬訓練時的大小

# ==============================
# 2. 複製 dataset.py 的 CLAHE 邏輯
# ==============================
class CLAHETransform:
    """
    複製自 dataset.py，用於視覺化檢測
    """
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8), p=0.5):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        self.p = p 

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img_np = np.array(img)
        
        if len(img_np.shape) == 3:
            lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            l2 = self.clahe.apply(l)
            lab = cv2.merge((l2, a, b))
            img_np = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            img_np = self.clahe.apply(img_np)

        return Image.fromarray(img_np)

# ==============================
# 3. 建立視覺化專用的 Transform 產生器
# (移除了 ToTensor 和 Normalize，方便肉眼觀察)
# ==============================
def get_vis_transform(aug_level, img_size=224):
    if aug_level == "none":
        return T.Compose([
            T.Resize((img_size, img_size)),
        ])
    
    elif aug_level == "light":
        return T.Compose([
            T.Resize((img_size + 32, img_size + 32)),
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
        ])
    
    elif aug_level == "medium":
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(10),
        ])
    
    elif aug_level == "strong":
        return T.Compose([
            # ★ 注意：為了讓你檢查 CLAHE 效果，這裡我設 p=1.0 (強制執行)
            # 實際訓練時你的設定是 p=0.5
            CLAHETransform(clip_limit=2.0, p=1.0), 

            T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(15),
            T.ColorJitter(
                brightness=0.1, 
                contrast=0.1, 
                saturation=0.1, 
                hue=0.01
            ),
        ])
    else:
        raise ValueError(f"Unknown level: {aug_level}")

# ==============================
# 4. 主程式
# ==============================
def main():
    if not DATA_DIR.exists():
        print(f"錯誤：找不到資料夾 {DATA_DIR}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 隨機抓取 4 張圖片
    all_images = list(DATA_DIR.glob("*.jpeg")) + list(DATA_DIR.glob("*.jpg")) + list(DATA_DIR.glob("*.png"))
    if not all_images:
        print("找不到任何圖片！")
        return

    selected_imgs = random.sample(all_images, 4)
    
    # 定義要測試的 Level
    levels = ["none", "light", "medium", "strong"]
    
    # 設定畫布 (Rows=圖片數, Cols=Level數)
    fig, axes = plt.subplots(len(selected_imgs), len(levels), figsize=(16, 12))
    
    # 設定 Column Title
    pad = 5
    for ax, col in zip(axes[0], levels):
        ax.annotate(col.upper(), xy=(0.5, 1), xytext=(0, pad),
                    xycoords='axes fraction', textcoords='offset points',
                    size='large', ha='center', va='baseline', weight='bold')

    print(f"正在生成 Augmentation 比較圖...")

    for row_idx, img_path in enumerate(selected_imgs):
        img_origin = Image.open(img_path).convert("RGB")
        
        for col_idx, level in enumerate(levels):
            # 取得該等級的 transform
            transform = get_vis_transform(level, img_size=IMG_SIZE)
            
            # 執行轉換
            img_aug = transform(img_origin)
            
            # 畫圖
            ax = axes[row_idx, col_idx]
            ax.imshow(img_aug)
            ax.axis('off')
            
            # 如果是第一欄，在左邊標註檔名
            if col_idx == 0:
                ax.text(-0.1, 0.5, img_path.name, transform=ax.transAxes, 
                        va='center', ha='right', fontsize=9, rotation=0)

    # 存檔
    plt.tight_layout()
    save_path = OUTPUT_DIR / "augmentation_levels_check.png"
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"\n[完成]！")
    print(f"圖片已儲存至: {save_path}")
    print(f"請下載該圖片，特別檢查 'STRONG' 那一欄：")
    print(f"1. 黑色背景雜訊是否過多？")
    print(f"2. 肺部紋理是否還清晰？")

if __name__ == "__main__":
    main()