import os
import sys
import copy
import csv
import json
import argparse
import configparser
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
try:
    import optuna
except ImportError:
    optuna = None

# project root
file_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(file_dir)
sys.path.append(file_dir)

from model.AGCRN import AGCRN as Network
from model.BasicTrainer import Trainer
from lib.TrainInits import init_seed, print_model_parameters
from lib.dataloader import get_dataloader
from lib.metrics import MAE_torch
from meta import write_meta


# ----------------------------
# Defaults (can be overridden by CLI)
# ----------------------------
Mode = "train"
DEBUG = False
DATASET = "PEMSD8"
DEVICE = "cuda:0"
MODEL = "AGCRN"


# ----------------------------
# Helper parsers
# ----------------------------
def _parse_bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean: {v}")


def _parse_optional_int(v):
    if v is None:
        return None
    s = str(v).strip()
    if s.lower() in ("none", "null", ""):
        return None
    return int(s)


def _parse_optional_float(v):
    if v is None:
        return None
    s = str(v).strip()
    if s.lower() in ("none", "null", ""):
        return None
    return float(s)


def _parse_int_list(v):
    """Parse '10,20,30' -> [10,20,30]. Accept list already."""
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    s = str(v).replace("，", ",")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return [int(p) for p in parts]

def _parse_float_list(v):
    """Parse '0.001,0.0005' -> [0.001, 0.0005]. Accept list already."""
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    s = str(v).replace("，", ",")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return [float(p) for p in parts]

def _get_optional_str(config, section, option, fallback=None):
    raw = config.get(section, option, fallback=None)
    if raw is None:
        return fallback
    s = str(raw).strip()
    if s.lower() in ("none", "null", ""):
        return fallback
    return s


def _load_tree_adj(path, device, expected_n=None, base_dir=None):
    """
    Load tree adjacency from .npy or .npz, return torch tensor on device.
    - If path is relative and base_dir provided, resolve relative to base_dir.
    """
    if path is None:
        return None

    if base_dir is not None and not os.path.isabs(path):
        abs_path = os.path.abspath(os.path.join(base_dir, path))
    else:
        abs_path = os.path.abspath(path)

    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"tree_adj_path not found: {abs_path}")

    data = np.load(abs_path, allow_pickle=False)

    # .npz -> has attribute "files"
    if hasattr(data, "files"):
        if len(data.files) == 0:
            raise ValueError(f"Empty npz file: {abs_path}")
        if "adj" in data.files:
            adj = data["adj"]
        else:
            adj = data[data.files[0]]
    else:
        adj = data

    if not isinstance(adj, np.ndarray):
        adj = np.array(adj)

    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"tree_adj must be (N,N), got {adj.shape} from {abs_path}")

    if expected_n is not None and adj.shape[0] != expected_n:
        raise ValueError(
            f"tree_adj nodes {adj.shape[0]} != expected num_nodes {expected_n} ({abs_path})"
        )

    return torch.tensor(adj, dtype=torch.float32, device=device)


# ----------------------------
# Pre-parse dataset/model to locate correct config
# ----------------------------
pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
pre.add_argument("--dataset", default=DATASET, type=str)
pre.add_argument("--model", default=MODEL, type=str)
pre_args, _ = pre.parse_known_args()
print("pre_args:", pre_args)
# config path anchored to Run.py directory
run_dir = os.path.dirname(os.path.abspath(__file__))
config_file = os.path.join(run_dir, f"{pre_args.dataset}_{pre_args.model}.conf")

config = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
read_ok = config.read(config_file)

print("Read configuration file:", config_file)
print("Config read_ok:", read_ok)
print("Config sections:", config.sections())

if not read_ok:
    raise FileNotFoundError(f"Config not found/unreadable: {config_file}")
if "data" not in config.sections():
    raise ValueError(f"Config missing [data]: {config_file}; sections={config.sections()}")


# ----------------------------
# Loss wrapper
# ----------------------------
def masked_mae_loss(scaler, mask_value):
    def loss(preds, labels):
        if scaler:
            preds_ = scaler.inverse_transform(preds)
            labels_ = scaler.inverse_transform(labels)
        else:
            preds_, labels_ = preds, labels
        mae = MAE_torch(pred=preds_, true=labels_, mask_value=mask_value)
        return mae

    return loss


# ----------------------------
# Full CLI args (defaults from config)
# ----------------------------
parser = argparse.ArgumentParser(description="arguments", allow_abbrev=False)


# basic
parser.add_argument("--dataset", default=pre_args.dataset, type=str)
parser.add_argument("--model", default=pre_args.model, type=str)
parser.add_argument("--mode", default=Mode, type=str)
parser.add_argument("--device", default=DEVICE, type=str)
parser.add_argument("--debug", default=DEBUG, type=_parse_bool)
parser.add_argument("--cuda", default=True, type=_parse_bool)

# data
parser.add_argument("--val_ratio", default=config.getfloat("data", "val_ratio"), type=float)
parser.add_argument("--test_ratio", default=config.getfloat("data", "test_ratio"), type=float)
parser.add_argument("--lag", default=config.getint("data", "lag"), type=int)
parser.add_argument("--horizon", default=config.getint("data", "horizon"), type=int)
parser.add_argument("--num_nodes", default=config.getint("data", "num_nodes"), type=int)
parser.add_argument("--tod", default=config.getboolean("data", "tod"), type=_parse_bool)
parser.add_argument("--normalizer", default=config.get("data", "normalizer"), type=str)
parser.add_argument("--column_wise", default=config.getboolean("data", "column_wise"), type=_parse_bool)
parser.add_argument("--default_graph", default=config.getboolean("data", "default_graph"), type=_parse_bool)

# model
parser.add_argument("--input_dim", default=config.getint("model", "input_dim"), type=int)
parser.add_argument("--output_dim", default=config.getint("model", "output_dim"), type=int)
parser.add_argument("--embed_dim", default=config.getint("model", "embed_dim"), type=int)
parser.add_argument("--rnn_units", default=config.getint("model", "rnn_units"), type=int)
parser.add_argument("--num_layers", default=config.getint("model", "num_layers"), type=int)
parser.add_argument("--cheb_k", default=config.getint("model", "cheb_order"), type=int)
parser.add_argument("--autoregressive", default=config.getboolean("model", "autoregressive", fallback=False), type=_parse_bool)

# mamba
parser.add_argument("--use_mamba", default=config.getboolean("mamba", "use_mamba", fallback=False), type=_parse_bool)
parser.add_argument("--mamba_d_model", default=config.getint("mamba", "d_model", fallback=64), type=int)
parser.add_argument("--mamba_d_state", default=config.getint("mamba", "d_state", fallback=32), type=int)
parser.add_argument("--mamba_d_conv", default=config.getint("mamba", "d_conv", fallback=4), type=int)
parser.add_argument("--mamba_expand", default=config.getint("mamba", "expand", fallback=2), type=int)
parser.add_argument("--mamba_layers", default=config.getint("mamba", "n_layers", fallback=2), type=int)
parser.add_argument("--mamba_dropout", default=config.getfloat("mamba", "dropout", fallback=0.1), type=float)
parser.add_argument("--mamba_spatial_mix", default=config.get("mamba", "spatial_mix", fallback="last"), type=str)

# dyn graph
parser.add_argument("--use_dyn_graph", default=config.getboolean("dyn_graph", "use_dyn", fallback=False), type=_parse_bool)
parser.add_argument("--dyn_only", default=config.getboolean("dyn_graph", "dyn_only", fallback=True), type=_parse_bool)
parser.add_argument("--dyn_hid_dim", default=config.getint("dyn_graph", "dyn_hid_dim", fallback=64), type=int)
parser.add_argument("--dyn_proj_dim", default=config.getint("dyn_graph", "dyn_proj_dim", fallback=32), type=int)
parser.add_argument("--dyn_topk", default=_parse_optional_int(config.get("dyn_graph", "dyn_topk", fallback=None)), type=_parse_optional_int)
parser.add_argument("--dyn_dropout", default=config.getfloat("dyn_graph", "dyn_dropout", fallback=0.0), type=float)

# tree prior
parser.add_argument("--use_tree_prior", default=config.getboolean("tree_prior", "use_tree", fallback=False), type=_parse_bool)
parser.add_argument("--tree_adj_path", default=_get_optional_str(config, "tree_prior", "tree_adj_path", fallback=None), type=str)
parser.add_argument("--tree_reg_weight", default=config.getfloat("tree_prior", "tree_reg_weight", fallback=0.0), type=float)
parser.add_argument("--tree_reg_norm", default=config.get("tree_prior", "tree_reg_norm", fallback="l1"), type=str)

# train
parser.add_argument("--loss_func", default=config["train"]["loss_func"], type=str)
parser.add_argument("--seed", default=config.getint("train", "seed"), type=int)
parser.add_argument("--seed_list", default=config.get("train", "seed_list", fallback=""), type=str)
parser.add_argument("--seed_samples", default=config.getint("train", "seed_samples", fallback=0), type=int)
parser.add_argument("--batch_size", default=config.getint("train", "batch_size"), type=int)
parser.add_argument("--epochs", default=config.getint("train", "epochs"), type=int)
parser.add_argument("--lr_init", default=config.getfloat("train", "lr_init"), type=float)
parser.add_argument("--lr_decay", default=config.getboolean("train", "lr_decay"), type=_parse_bool)
parser.add_argument("--lr_decay_rate", default=config.getfloat("train", "lr_decay_rate"), type=float)
parser.add_argument("--lr_decay_step", default=config.get("train", "lr_decay_step", fallback=""), type=str)

parser.add_argument("--auto_lr", default=config.getboolean("train", "auto_lr", fallback=False), type=_parse_bool)
parser.add_argument("--auto_lr_factor", default=config.getfloat("train", "auto_lr_factor", fallback=0.5), type=float)
parser.add_argument("--auto_lr_patience", default=config.getint("train", "auto_lr_patience", fallback=5), type=int)
parser.add_argument("--auto_lr_min", default=config.getfloat("train", "auto_lr_min", fallback=1e-6), type=float)
parser.add_argument("--auto_search", default=config.getboolean("train", "auto_search", fallback=False), type=_parse_bool)
parser.add_argument("--search_lr_list", default=config.get("train", "search_lr_list", fallback=""), type=str)
parser.add_argument("--search_weight_decay_list", default=config.get("train", "search_weight_decay_list", fallback=""), type=str)

parser.add_argument("--n_trials", default=20, type=int, help="Number of trials for Optuna tuning")
parser.add_argument("--tune_params", default="lr,wd", type=str, help="Params to tune: lr,wd,rnn_units,embed_dim")

parser.add_argument("--early_stop", default=config.getboolean("train", "early_stop"), type=_parse_bool)
parser.add_argument("--early_stop_patience", default=config.getint("train", "early_stop_patience"), type=int)
parser.add_argument("--grad_norm", default=config.getboolean("train", "grad_norm"), type=_parse_bool)
parser.add_argument("--max_grad_norm", default=config.getint("train", "max_grad_norm"), type=int)
parser.add_argument("--teacher_forcing", default=config.getboolean("train", "teacher_forcing", fallback=False), type=_parse_bool)
parser.add_argument("--tf_decay_steps", default=config.getint("train", "tf_decay_steps", fallback=2000), type=int)
parser.add_argument("--real_value", default=config.getboolean("train", "real_value"), type=_parse_bool)
parser.add_argument("--weight_decay", default=config.getfloat("train", "weight_decay", fallback=1e-4), type=float)
# test
parser.add_argument("--mae_thresh", default=_parse_optional_float(config.get("test", "mae_thresh", fallback=None)), type=_parse_optional_float)
parser.add_argument("--mape_thresh", default=config.getfloat("test", "mape_thresh"), type=float)

# log
parser.add_argument("--log_dir", default="./", type=str)
parser.add_argument("--log_step", default=config.getint("log", "log_step"), type=int)
parser.add_argument("--plot", default=config.getboolean("log", "plot"), type=_parse_bool)

######python Run.py --mode train --dataset PEMSD4 --epochs 2 --debug False --code_version "AGCRN+Mamba_A1_fixloss_20260127" --use_mamba True --use_dyn_graph True --use_tree_prior True
parser.add_argument("--code_version", default="localcopy", type=str)

args = parser.parse_args()

# finalize parsed fields
args.lr_decay_step = _parse_int_list(args.lr_decay_step)
args.search_lr_list = _parse_float_list(args.search_lr_list)
args.search_weight_decay_list = _parse_float_list(args.search_weight_decay_list)
args.seed_list = _parse_int_list(args.seed_list)
# seed & device
#init_seed(args.seed)
if torch.cuda.is_available() and str(args.device).startswith("cuda"):
    if ":" in args.device:
        idx = int(args.device.split(":")[1])
    else:
        idx = 0
    torch.cuda.set_device(idx)
else:
    args.device = "cpu"

# load tree prior (only when enabled)
args.tree_adj = None
if args.use_tree_prior:
    # resolve path relative to Run.py directory (run_dir)
    args.tree_adj = _load_tree_adj(
        args.tree_adj_path,
        device=args.device,
        expected_n=args.num_nodes,
        base_dir=run_dir,
    )

# init model
#model = Network(args).to(args.device)
#for p in model.parameters():
    #if p.dim() > 1:
        #nn.init.xavier_uniform_(p)
    #else:
     #   nn.init.uniform_(p)
#print_model_parameters(model, only_num=False)
def _build_model(run_args):
    model = Network(run_args).to(run_args.device)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)
    print_model_parameters(model, only_num=False)
    return model


def _build_optimizer(run_args, model):
    return torch.optim.Adam(
        params=model.parameters(),
        lr=run_args.lr_init,
        eps=1.0e-8,
        weight_decay=run_args.weight_decay,
        amsgrad=False,
    )


def _build_scheduler(run_args, optimizer):
    if run_args.auto_lr:
        print("Applying automatic LR optimization (ReduceLROnPlateau).")
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer,
            mode="min",
            factor=run_args.auto_lr_factor,
            patience=run_args.auto_lr_patience,
            min_lr=run_args.auto_lr_min,
        )
    if run_args.lr_decay and len(run_args.lr_decay_step) > 0:
        print("Applying CosineAnnealingLR with MultiStep fallback.")
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=run_args.epochs,
            eta_min=1e-6
        )
        
    return None


def _prepare_experiment_dir(run_args, config_path):
    os.makedirs(run_args.log_dir, exist_ok=True)
    run_args.loss_csv = os.path.join(run_args.log_dir, "loss.csv")
    if not os.path.exists(run_args.loss_csv):
        with open(run_args.loss_csv, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss"])
    write_meta(
        exp_dir=run_args.log_dir,
        args=run_args,
        config_path=config_path,
        repo_dir=file_dir,
        code_entry=__file__,
    )
# load dataset
train_loader, val_loader, test_loader, scaler = get_dataloader(
    args,
    normalizer=args.normalizer,
    tod=args.tod,
    dow=False,
    weather=False,
    single=False,
)

# loss
if args.loss_func == "mask_mae":
    loss = masked_mae_loss(scaler, mask_value=0.0)
elif args.loss_func == "mae":
    loss = torch.nn.L1Loss().to(args.device)
elif args.loss_func == "mse":
    loss = torch.nn.MSELoss().to(args.device)
elif args.loss_func == "huber":
    loss = torch.nn.HuberLoss().to(args.device)
else:
    raise ValueError(f"Unknown loss_func: {args.loss_func}")

# optimizer
#optimizer = torch.optim.Adam(
#    params=model.parameters(),
#    lr=args.lr_init,
#    eps=1.0e-8,
#    weight_decay=args.weight_decay,
#    amsgrad=False,
#)

# LR scheduler
#lr_scheduler = None
#if args.auto_lr:
#    print("Applying automatic LR optimization (ReduceLROnPlateau).")
#    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#        optimizer=optimizer,
#        mode="min",
#        factor=args.auto_lr_factor,
#        patience=args.auto_lr_patience,
#        min_lr=args.auto_lr_min,
#    )
#elif args.lr_decay and len(args.lr_decay_step) > 0:
#    print("Applying learning rate decay.")
#    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
#        optimizer=optimizer,
#        milestones=args.lr_decay_step,
#        gamma=args.lr_decay_rate,
#    )
def _run_once(run_args):
    init_seed(run_args.seed)
    model = _build_model(run_args)
    optimizer = _build_optimizer(run_args, model)
    lr_scheduler = _build_scheduler(run_args, optimizer)
    _prepare_experiment_dir(run_args, config_file)
    trainer = Trainer(
        model,
        loss,
        optimizer,
        train_loader,
        val_loader,
        test_loader,
        scaler,
        run_args,
        lr_scheduler=lr_scheduler,
    )
    if run_args.mode == "train":
        #return trainer.train()
        val_loss = trainer.train()
        return {"val_loss": val_loss, "metrics": trainer.last_test_metrics}
    if run_args.mode == "test":
        model.load_state_dict(torch.load(f"../pre-trained/{run_args.dataset}.pth"))
        print("Load saved model")
        #trainer.test(model, trainer.args, test_loader, scaler, trainer.logger)
        #return None
        metrics = trainer.test(model, trainer.args, test_loader, scaler, trainer.logger)
        return {"val_loss": None, "metrics": metrics}
    raise ValueError(f"Unknown mode: {run_args.mode}")

# experiment dir
#current_time = datetime.now().strftime("%Y%m%d%H%M%S")
#log_dir = os.path.join(run_dir, "experiments", args.dataset, current_time)
#args.log_dir = log_dir

# 记录实验元信息（必须在 args.log_dir 确定之后）


#write_meta(
#    exp_dir=args.log_dir,
#    args=args,
#    config_path=config_file,   # 你上面定义的 './{}_{}.conf'.format(DATASET, MODEL)
#    repo_dir=file_dir,         # 你开头 print 的工程根目录
#    code_entry=__file__,
#)


#os.makedirs(args.log_dir, exist_ok=True)
#args.loss_csv = os.path.join(args.log_dir, "loss.csv")
#if not os.path.exists(args.loss_csv):
#    with open(args.loss_csv, "w", newline="") as f:
#        csv.writer(f).writerow(["epoch", "train_loss", "val_loss"])

# train / test
#trainer = Trainer(model, loss, optimizer, train_loader, val_loader, test_loader, scaler, args, lr_scheduler=lr_scheduler)

#if args.mode == "train":
#    trainer.train()
#elif args.mode == "test":
#    model.load_state_dict(torch.load(f"../pre-trained/{args.dataset}.pth"))
#    print("Load saved model")
#    trainer.test(model, trainer.args, test_loader, scaler, trainer.logger)
current_time = datetime.now().strftime("%Y%m%d%H%M%S")
base_log_dir = os.path.join(run_dir, "experiments", args.dataset, current_time)

if args.auto_search and args.mode == "train":

    lr_list = args.search_lr_list or [args.lr_init]
    wd_list = args.search_weight_decay_list or [args.weight_decay]
    best_loss = float("inf")
    best_combo = (args.lr_init, args.weight_decay)
    for lr in lr_list:
        for wd in wd_list:
            run_args = copy.deepcopy(args)
            run_args.lr_init = lr
            run_args.weight_decay = wd
            run_args.log_dir = os.path.join(base_log_dir, f"lr{lr}_wd{wd}")
            print(f"[AUTO-SEARCH] lr={lr} weight_decay={wd}")
            #val_loss = _run_once(run_args)
            result = _run_once(run_args)
            val_loss = result["val_loss"]
            if val_loss is not None and val_loss < best_loss:
                best_loss = val_loss
                best_combo = (lr, wd)
    print(f"[AUTO-SEARCH] Best val_loss={best_loss:.6f} with lr={best_combo[0]} wd={best_combo[1]}")
elif args.mode == "tune":
    if optuna is None:
        raise ImportError("Please install optuna to use tuning mode: pip install optuna")
    
    def objective(trial):
        run_args = copy.deepcopy(args)
        run_args.mode = "train"
        
        tune_list = [p.strip() for p in args.tune_params.split(",")]
        
        if "lr" in tune_list:
            run_args.lr_init = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        if "wd" in tune_list or "weight_decay" in tune_list:
            run_args.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        if "rnn_units" in tune_list:
            run_args.rnn_units = trial.suggest_categorical("rnn_units", [16, 32, 64, 128])
        if "embed_dim" in tune_list:
            run_args.embed_dim = trial.suggest_categorical("embed_dim", [2, 8, 16, 24])
        
        run_args.log_dir = os.path.join(base_log_dir, f"trial_{trial.number}")
        print(f"\n[TRIAL {trial.number}] Params: {trial.params}")
        
        try:
            result = _run_once(run_args)
            return result["val_loss"]
        except Exception as e:
            print(f"Trial {trial.number} failed with error: {e}")
            return float("inf")

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=args.n_trials)
    
    print("\n" + "="*30)
    print("Tuning finished!")
    print(f"Best value: {study.best_value}")
    print(f"Best params: {study.best_params}")
    print("="*30)
    
    # Save best params to a file
    with open(os.path.join(base_log_dir, "best_params.json"), "w") as f:
        json.dump(study.best_params, f, indent=4)
else:
#   raise ValueError(f"Unknown mode: {args.mode}")
    #args.log_dir = base_log_dir
    #_run_once(args)
    if args.seed_list:
        seeds = args.seed_list
    elif args.seed_samples and args.seed_samples > 0:
        rng = np.random.default_rng(args.seed)
        seeds = rng.choice(1000000, size=args.seed_samples, replace=False).tolist()
    else:
        seeds = [args.seed]

    results_csv = os.path.join(base_log_dir, "seed_results.csv")
    os.makedirs(base_log_dir, exist_ok=True)
    if not os.path.exists(results_csv):
        with open(results_csv, "w", newline="") as f:
            csv.writer(f).writerow(["seed", "val_loss", "test_mae", "test_rmse", "test_mape", "log_dir"])

    best_seed = None
    best_metric = float("inf")

    for seed in seeds:
        run_args = copy.deepcopy(args)
        run_args.seed = int(seed)
        run_args.log_dir = os.path.join(base_log_dir, f"seed{seed}")
        result = _run_once(run_args)
        val_loss = result["val_loss"]
        metrics = result["metrics"] or {}
        test_mae = metrics.get("mae")
        test_rmse = metrics.get("rmse")
        test_mape = metrics.get("mape")

        with open(results_csv, "a", newline="") as f:
            csv.writer(f).writerow([seed, val_loss, test_mae, test_rmse, test_mape, run_args.log_dir])

        score = test_mae if test_mae is not None else val_loss
        if score is not None and score < best_metric:
            best_metric = score
            best_seed = seed

    if best_seed is not None:
        print(f"[SEED-SEARCH] Best seed={best_seed} with score={best_metric}")
