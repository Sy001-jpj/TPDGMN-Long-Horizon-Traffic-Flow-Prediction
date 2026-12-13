import argparse, csv
import numpy as np

def parse_args():
    p = argparse.ArgumentParser("Convert pems08.npz (row,col,data weight) to distance.csv")
    p.add_argument("--npz", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", default="neglog", choices=["neglog", "inv"])
    p.add_argument("--eps", type=float, default=1e-6)
    return p.parse_args()

def main():
    args = parse_args()
    f = np.load(args.npz, allow_pickle=True)
    row = f["row"].astype(int)
    col = f["col"].astype(int)
    w = f["data"].astype(float)

    with open(args.out, "w", newline="") as fp:
        cw = csv.writer(fp)
        cw.writerow(["from", "to", "cost"])
        for r, c, ww in zip(row, col, w):
            if r == c:
                continue
            if args.mode == "neglog":
                cost = float(-np.log(ww + args.eps))
            else:
                cost = float(1.0 / (ww + args.eps))
            cw.writerow([int(r), int(c), cost])

    print("saved:", args.out, "edges:", len(w), "mode:", args.mode)

if __name__ == "__main__":
    main()
