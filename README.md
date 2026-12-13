# TPDGMN: Tree-Prior Dynamic Graph Mamba Network for Long-Horizon Traffic Flow Prediction

**DOI:** [10.1145/3821244.3821355](https://doi.org/10.1145/3821244.3821355)

This repository contains the reference implementation of TPDGMN for multi-step traffic flow
prediction. It is intended as source-code reference; see the paper for the method description,
experimental setup and reported findings.

---

## Overview

TPDGMN extends the [AGCRN](https://github.com/LeiBAI/AGCRN) baseline along three axes:

1. **Mamba temporal encoder** — replaces the recursive RNN time encoder with a selective state
   space model applied per node, reducing the serial cost of long input windows.
2. **Dynamic graph learner** — produces a time-varying adjacency matrix from the input batch
   instead of relying solely on static node embeddings.
3. **Tree-structure prior** — a hierarchical-clustering adjacency derived from road-network
   shortest-path distances, used as a structural regulariser on the learned graph.

---

## Architecture

```
                    input x  (B, T, N, 1)
                            │
          ┌─────────────────┴─────────────────┐
          ▼                                   ▼
 DynamicGraphLearner                 NodeWiseMambaEncoder
 (per-batch attention,               (per-node selective SSM,
  top-k sparsified)                   n_layers stacked)
          │                                   │
          └─────────────► A_dyn (B, N, N)     │
                            │                 │
                            ▼                 ▼
                        AVWGCN  (graph convolution, cheb_k = 2)
                            │
                            ▼
                    end_conv  (one-shot horizon head)
                            │
                            ▼
                     ŷ  (B, horizon, N, 1)

  training objective:  L1(ŷ, y)  +  λ · ‖A_dyn − A_tree‖
```

`A_tree` is a fixed adjacency built by hierarchical clustering over road-network shortest-path
distances (`model/tools/build_tree_adj.py`), shipped in `data/PeMSD4/tree_adj.npy` and
`data/PeMSD8/tree_adj.npy`.

---

## Repository structure

```
.
├── data/
│   ├── PeMSD4/  pems04.npz  distance.csv  tree_adj.npy
│   └── PeMSD8/  pems08.npz  distance.csv  tree_adj.npy
├── lib/
│   ├── add_window.py        sliding-window / horizon construction
│   ├── dataloader.py        normalisation, train-val-test split, DataLoader assembly
│   ├── load_dataset.py      reads pems04.npz / pems08.npz
│   ├── logger.py            run logger
│   ├── metrics.py           MAE / RMSE / MAPE implementations
│   ├── normalization.py     standard / min-max scalers
│   └── TrainInits.py        seeding and parameter counting
└── model/
    ├── Run.py               entry point: config loading, argument parsing, run loop
    ├── AGCRN.py             TPDGMN backbone (Mamba encoder + AVWGCN; optional RNN encoder)
    ├── TemporalMamba.py     per-node Mamba encoder with gated residual blocks
    ├── DynGraph.py          dynamic graph learner
    ├── AGCN.py              AVWGCN module used for spatial mixing
    ├── AGCRNCell.py         original AGCRN recurrent cell (used when use_mamba = False)
    ├── BasicTrainer.py      training / evaluation loop and tree-prior regulariser
    ├── meta.py              per-run metadata dump
    ├── PEMSD4_AGCRN.conf    minimal configuration for PeMSD4
    ├── PEMSD8_AGCRN.conf    minimal configuration for PeMSD8
    └── tools/
        ├── build_tree_adj.py      builds tree_adj.npy from distance.csv
        ├── convert_npz_to_csv.py  converts an .npz archive to CSV
        ├── npz_to_distance_csv.py converts an .npz archive to a distance edge list
        └── plot_loss.py           plots loss.csv
```

---

## Dataset

| Dataset  | Nodes | Timesteps | Days | `.npz` shape      | dtype   | `distance.csv` rows |
|----------|-------|-----------|------|-------------------|---------|---------------------|
| PeMSD4   | 307   | 16,992    | 59   | `(16992, 307, 3)` | float64 | 340                 |
| PeMSD8   | 170   | 17,856    | 62   | `(17856, 170, 1)` | float32 | 336                 |

Both derive from the pre-processed PeMS archives released with
[ASTGCN](https://github.com/Davidham3/ASTGCN/tree/master/data). PeMSD4 ships three channels
(flow / occupancy / speed) while PeMSD8 ships flow only; `lib/load_dataset.py` always reads
channel 0, so both layouts work unchanged. Sampling interval is 5 minutes.

`distance.csv` is the road-network edge list (`from, to, cost`). The tree prior is derived from it
and can be regenerated with:

```bash
cd model
python tools/build_tree_adj.py \
    --distance-csv ../data/PeMSD4/distance.csv \
    --output       ../data/PeMSD4/tree_adj.npy \
    --num-nodes    307 \
    --method       average
```

> `tree_adj.npy` is loaded through `tree_adj_path`, resolved relative to the `model/` directory.
> Training stops with `FileNotFoundError` if it is missing.

---

## Environment

Python 3.10 is required (`meta.py` uses PEP 604 type hints).

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`mamba-ssm` compiles CUDA kernels and needs a matching CUDA toolkit plus `nvcc` at install time.
The default configuration requires it; setting `use_mamba = False` falls back to the original AGCRN
recurrent encoder, which needs no CUDA extension.

---

## Usage

`Run.py` derives its config path from the arguments as `<model/ directory>/<dataset>_<model>.conf`,
so the configuration filenames must keep their current form.

```bash
cd model

# PeMSD4
python Run.py --mode train --dataset PEMSD4 --device cuda:0

# PeMSD8
python Run.py --mode train --dataset PEMSD8 --device cuda:0
```

Any config value can be overridden on the command line:

```bash
python Run.py --mode train --dataset PEMSD4 --epochs 30 --seed 10 \
    --lr_init 0.0005 --use_tree_prior True --tree_reg_weight 0.007
```

Outputs are written to `model/experiments/<dataset>/<timestamp>/seed<k>/`:

```
seed<k>/
├── best_model.pth
├── loss.csv
├── run.log
├── config.conf     copy of the config used for this run
├── args.json       fully resolved arguments
└── meta.txt  paths.txt  seed.txt  command.txt  code_version.txt
```

### Configuration

The two bundled `.conf` files are minimal: they list only the keys that `Run.py` reads, plus the
three component switches. They omit optional keys such as `seed_list`, `seed_samples` and
`autoregressive`, which fall back to their defaults in `Run.py` (a single seed per invocation).

| Section       | Key                | Meaning                                                          |
|---------------|--------------------|------------------------------------------------------------------|
| `[data]`      | `num_nodes`        | 307 (PeMSD4) / 170 (PeMSD8)                                      |
|               | `lag` / `horizon`  | input window / prediction length, in 5-minute steps              |
| `[model]`     | `rnn_units`        | hidden width of the encoder                                      |
|               | `embed_dim`        | node-embedding width                                             |
|               | `cheb_order`       | Chebyshev order of the graph convolution                         |
| `[mamba]`     | `use_mamba`        | `True` → Mamba encoder, `False` → original AGCRN RNN encoder     |
|               | `d_model`          | Mamba internal width                                             |
|               | `spatial_mix`      | `last` (encode last step only) or `all` (encode every step)       |
| `[dyn_graph]` | `use_dyn`          | enable the dynamic graph learner                                 |
|               | `dyn_only`         | `True` → pure learned graph, `False` → average with node-embedding graph |
|               | `dyn_topk`         | keep only the top-k neighbours per node                          |
| `[tree_prior]`| `use_tree`         | enable the tree-prior regulariser                                |
|               | `tree_reg_weight`  | λ applied to the tree-prior term                                 |
|               | `tree_reg_norm`    | `l1` or `l2`                                                     |

Setting all three switches to `False` reduces the model to the original AGCRN baseline.

---

## Citation

```bibtex
@inproceedings{tpdgmn2026,
  title     = {TPDGMN: Tree-Prior Dynamic Graph Mamba Network for
               Long-Horizon Traffic Flow Prediction},
  author    = {TODO},
  booktitle = {TODO},
  year      = {2026},
  doi       = {10.1145/3821244.3821355}
}
```

---

## Acknowledgements

This work builds on [AGCRN](https://github.com/LeiBAI/AGCRN) (Bai et al., NeurIPS 2020) for the
baseline architecture and training scaffold, and uses the PeMSD4 / PeMSD8 pre-processing released
with [ASTGCN](https://github.com/Davidham3/ASTGCN). We thank the authors for making their code and
data publicly available.

## License

[MIT](LICENSE). Portions of this codebase are derived from AGCRN and remain under its original
copyright; see the `LICENSE` file.
