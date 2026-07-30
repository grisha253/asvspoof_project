"""Download the WandB history of a training run into CSV files.

The report figures are drawn from these CSVs rather than from WandB screenshots.

    python scripts/export_wandb_logs.py --run <entity>/<project>/<run_id>

The last evaluation of the final epoch is logged after the last training step, and
that point did not reach the WandB backend for run y2s1lnby, so it is recovered
from the local training log written by the template. The template writes that log
to saved/<run_name>/info.log, which is not tracked by git; the copy belonging to
the reported run is kept in logs/ and is what --info-log points at by default.
Every recovered row is marked in the `source` column.
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import wandb

ROOT = Path(__file__).resolve().parent.parent
EPOCH_LEN = 1586

TRAIN_COLS = ["loss_train", "grad_norm_train", "Accuracy_train", "learning rate_train"]
DEV_COLS = ["loss_dev", "EER_dev", "Accuracy_dev"]


def parse_info_log(path):
    """Read per-epoch metrics out of the template's plain-text training log."""
    epochs, current = [], {}
    pattern = re.compile(r"(epoch|dev_loss|dev_EER|dev_Accuracy)\s+:\s+([0-9.eE+-]+)")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.search(line)
        if not match:
            continue
        name, value = match.group(1), float(match.group(2))
        if name == "epoch":
            if current:
                epochs.append(current)
            current = {"epoch": int(value)}
        else:
            current[name] = value
    if current:
        epochs.append(current)
    return pd.DataFrame(epochs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run", default="goodb5464-hse-university/asvspoof2019-lcnn/y2s1lnby"
    )
    parser.add_argument("--info-log", default="logs/lcnn-gpu-3.info.log")
    parser.add_argument("--out", default="logs")
    args = parser.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(exist_ok=True)

    history = pd.DataFrame(list(wandb.Api(timeout=60).run(args.run).scan_history()))
    print(f"downloaded {len(history)} history rows from {args.run}")

    train = history[history["loss_train"].notna()][["_step"] + TRAIN_COLS]
    train.to_csv(out_dir / "train_loss.csv", index=False)
    print(f"train_loss.csv: {len(train)} rows")

    dev = history[history["EER_dev"].notna()][["_step"] + DEV_COLS].copy()
    dev["epoch"] = (dev["_step"] / EPOCH_LEN).round().astype(int)
    dev["source"] = "wandb"

    info_path = ROOT / args.info_log
    if info_path.exists():
        local = parse_info_log(info_path)
        missing = local[~local["epoch"].isin(dev["epoch"])].dropna()
        for _, row in missing.iterrows():
            dev.loc[len(dev)] = {
                "_step": int(row["epoch"] * EPOCH_LEN),
                "loss_dev": row["dev_loss"],
                "EER_dev": row["dev_EER"],
                "Accuracy_dev": row["dev_Accuracy"],
                "epoch": int(row["epoch"]),
                "source": "info.log",
            }
        if len(missing):
            print(f"recovered epochs {list(missing['epoch'])} from {args.info_log}")

    dev = dev.sort_values("epoch")
    dev.to_csv(out_dir / "dev_metrics.csv", index=False)
    print(f"dev_metrics.csv: {len(dev)} rows")
    print(dev.to_string(index=False))


if __name__ == "__main__":
    main()
