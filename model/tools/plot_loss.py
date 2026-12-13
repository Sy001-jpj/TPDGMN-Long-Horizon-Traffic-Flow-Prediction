import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt

def main(exp_dir: str):
    csv_path = os.path.join(exp_dir, "loss.csv")
    out_path = os.path.join(exp_dir, "loss_curve.png")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"loss.csv not found: {csv_path}\n"
            f"请先确认训练阶段是否把 loss 写入 experiments/.../loss.csv"
        )

    df = pd.read_csv(csv_path)

    plt.figure()
    plt.plot(df["epoch"], df["train_loss"], label="train")

    if "val_loss" in df.columns and df["val_loss"].notna().any():
        plt.plot(df["epoch"], df["val_loss"], label="val")

    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True)
    args = parser.parse_args()
    main(args.exp_dir)
import os
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 关键：无界面后端，服务器/容器必备
import matplotlib.pyplot as plt

def main(exp_dir: str):
    csv_path = os.path.join(exp_dir, "loss.csv")
    out_path = os.path.join(exp_dir, "loss_curve.png")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"loss.csv not found: {csv_path}")

    df = pd.read_csv(csv_path)

    plt.figure()
    plt.plot(df["epoch"], df["train_loss"], label="train")
    if "val_loss" in df.columns and df["val_loss"].notna().any():
        plt.plot(df["epoch"], df["val_loss"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"[OK] saved: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True)
    args = parser.parse_args()
    main(args.exp_dir)
