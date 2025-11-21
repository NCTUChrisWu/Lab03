# src/extract_tb.py

import os
from pathlib import Path
import pandas as pd
from collections import defaultdict
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOG_ROOT = "../logs"
OUT_DIR = "../logs/extracted"
METRICS = ["Loss/train", "Loss/val", "F1/train", "F1/val"]


def extract_events(log_dir):
    """
    Read ALL TensorBoard event files in a directory and extract
    scalar values by step (epoch).
    """
    log_dir = Path(log_dir)

    event_files = [f for f in log_dir.iterdir() if f.name.startswith("events.out")]
    if not event_files:
        print(f"[Skip] No event files in {log_dir}")
        return None

    print(f"  -> Found {len(event_files)} event files")

    # 用 dict: tag -> {step -> value}
    data = {tag: {} for tag in METRICS}

    # 一個檔一個檔讀，能讀到的 scalar 全部塞進來
    for ef in sorted(event_files):
        print(f"     reading {ef.name}")
        ea = EventAccumulator(str(ef))
        ea.Reload()

        available = ea.Tags().get("scalars", [])
        for tag in METRICS:
            if tag not in available:
                continue
            events = ea.Scalars(tag)
            for e in events:
                # 如果同一個 step 在多個檔出現，以「最後讀到的」為準
                data[tag][e.step] = e.value

    # 如果四個 tag 都是空的，就回傳 None
    if all(len(d) == 0 for d in data.values()):
        print("    (no target scalars found in any event file)")
        return None

    # 蒐集所有 step
    steps = sorted(set().union(*[set(d.keys()) for d in data.values()]))

    rows = []
    for s in steps:
        row = {"epoch": s}
        for tag in METRICS:
            row[tag] = data[tag].get(s, None)
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    log_root = Path(LOG_ROOT)
    output_root = Path(OUT_DIR)
    output_root.mkdir(exist_ok=True)

    for model_dir in log_root.iterdir():
        if not model_dir.is_dir():
            continue
        model_name = model_dir.name

        print(f"\n[Model] {model_name}")
        df = extract_events(model_dir)
        if df is None:
            print("  -> No valid scalars, skip.")
            continue

        out_path = output_root / f"{model_name}_curve.csv"
        df.to_csv(out_path, index=False)
        print(f"  -> Saved {out_path}")

    print("\nDone! All curves extracted.")


if __name__ == "__main__":
    main()
