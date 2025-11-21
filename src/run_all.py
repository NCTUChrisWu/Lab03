# src/run_all.py
import os
import subprocess

models = [
    "resnet18",
    "efficientnet_b0",
    "efficientnet_b1",
    "efficientnet_b2",
    "efficientnet_b3",
    "convnext_tiny",
    "vit_base_patch16_224"
]

for model in models:
    print(f"\n==============================")
    print(f"   Training model: {model}")
    print(f"==============================\n")

    save_path = f"../checkpoints/best_{model}.pth"
    submission_path = f"../submission/{model}.csv"
    log_dir = f"../logs/{model}"

    # 執行訓練
    subprocess.run([
        "python", "train.py",
        "--do_train",
        "--model", model,
        "--save_path", save_path,
        "--log_dir", log_dir
    ])

    # 執行測試（產生 submission）
    subprocess.run([
        "python", "train.py",
        "--do_test",
        "--model", model,
        "--save_path", save_path,
        "--submission", submission_path
    ])

print("\nAll models finished training & testing!")
