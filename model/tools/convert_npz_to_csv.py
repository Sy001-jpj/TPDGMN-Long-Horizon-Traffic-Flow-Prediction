import argparse
import csv
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a PeMS npz file (data[T,N,D]) to CSV."
    )
    parser.add_argument("--npz", required=True, help="Path to pemsXX.npz file")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument(
        "--channel",
        type=int,
        default=0,
        help="Feature channel to export (default: 0, traffic flow)",
    )
    return parser.parse_args()


def resolve_path(path: str) -> str:
    if os.path.exists(path):
        return path
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidate = os.path.join(repo_root, path)
    if os.path.exists(candidate):
        return candidate
    raise FileNotFoundError(
        f"Could not find file: {path}. Tried relative to repo root: {candidate}"
    )


def normalize_data_array(data: np.ndarray) -> np.ndarray:
    if data.ndim == 1 and data.dtype == object:
        if data.size == 1 and isinstance(data.item(), dict) and "data" in data.item():
            data = np.asarray(data.item()["data"])
        else:
            try:
                stacked = np.stack(data)
            except ValueError as exc:
                raise ValueError(
                    "Unexpected 1D object array in npz; cannot stack elements."
                ) from exc
            if stacked.ndim == 3:
                data = stacked.transpose(1, 0, 2)
            elif stacked.ndim == 2:
                data = stacked.T
            else:
                data = stacked
    return data


def normalize_channel(data: np.ndarray, channel: int) -> np.ndarray:
    if data.ndim == 3:
        if channel < 0 or channel >= data.shape[2]:
            raise ValueError(
                f"channel {channel} out of range for data shape {data.shape}"
            )
        data = data[:, :, channel]
    elif data.ndim != 2:
        raise ValueError(f"Unexpected data shape {data.shape}; expected 2D or 3D")
    return data


def load_npz(npz_path: str, channel: int) -> np.ndarray:
    resolved = resolve_path(npz_path)
    data = np.load(resolved, allow_pickle=True)["data"]
    data = normalize_data_array(data)
    return normalize_channel(data, channel)


def load_h5(h5_path: str, channel: int) -> np.ndarray:
    import h5py

    resolved = resolve_path(h5_path)
    with h5py.File(resolved, "r") as f:
        # 你的文件结构已确认是 pandas HDFStore：
        # data/axis0, data/axis1, data/block0_items, data/block0_values(T,N)
        if "data" in f and isinstance(f["data"], h5py.Group):
            g = f["data"]
            if "block0_values" in g:
                data = g["block0_values"][()]
            else:
                # 兜底：在 /data 里选最大的 2D/3D dataset
                best = None  # (numel, name)
                for name, obj in g.items():
                    if isinstance(obj, h5py.Dataset) and len(obj.shape) in (2, 3):
                        numel = int(np.prod(obj.shape))
                        if best is None or numel > best[0]:
                            best = (numel, name)
                if best is None:
                    raise KeyError(f"No 2D/3D dataset found under /data in {h5_path}")
                data = g[best[1]][()]
        else:
            raise KeyError(f"Expected group '/data' in {h5_path}, found keys: {list(f.keys())}")

    data = np.asarray(data)
    return normalize_channel(data, channel)



def write_csv(data: np.ndarray, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    num_nodes = data.shape[1]
    header = [f"sensor_{i}" for i in range(num_nodes)]

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(data.tolist())


def main() -> None:
    args = parse_args()
    if args.npz.lower().endswith((".h5", ".hdf5")):
        data = load_h5(args.npz, args.channel)
    else:
        data = load_npz(args.npz, args.channel)
    output_path = args.output
    if not os.path.isabs(output_path):
        output_path = os.path.join(
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
            output_path,
        )
    write_csv(data, output_path)
    print(f"saved: {output_path} shape={data.shape}")


if __name__ == "__main__":
    main()