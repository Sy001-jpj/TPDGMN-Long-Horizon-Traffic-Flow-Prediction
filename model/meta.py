# meta.py
from __future__ import annotations
import os, sys, json, time, platform, subprocess, shutil
from pathlib import Path

def _run(cmd: list[str], cwd: str | None = None) -> str:
    try:
        out = subprocess.check_output(cmd, cwd=cwd, stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception as e:
        return f"<unavailable: {e}>"

def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", errors="replace")

def _dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)



def write_meta(
    exp_dir: str | Path,
    args=None,
    config_path: str | Path | None = None,
    repo_dir: str | Path | None = None,
    code_entry: str | Path | None = None,
) -> Path:
    """
    在 exp_dir 下生成可复现的实验元文件集合：
      - args.json
      - config.conf (copy)
      - command.txt
      - code_version.txt
      - seed.txt
      - paths.txt
      - meta.txt (汇总)
    """
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    repo_dir = Path(repo_dir) if repo_dir else Path.cwd()

    # 1) command.txt
    cmdline = " ".join([_quote(x) for x in sys.argv])
    _write_text(exp_dir / "command.txt", cmdline + "\n")

    # 2) args.json
    if args is None:
        args_dict = {}
    elif isinstance(args, dict):
        args_dict = args
    else:
        args_dict = vars(args) if hasattr(args, "__dict__") else {"args": str(args)}
    _dump_json(exp_dir / "args.json", args_dict)

    # 3) seed.txt（优先从 args.seed）
    seed = args_dict.get("seed", "<none>")
    _write_text(exp_dir / "seed.txt", str(seed) + "\n")

    # 4) config.conf：原文件复制进来（保证后续你改了原 conf 也不影响复现）
    if config_path:
        config_path = Path(config_path)
        if config_path.exists():
            shutil.copyfile(config_path, exp_dir / config_path.name)  # e.g. PEMSD4_AGCRN.conf
            # 同时提供一个固定名（你要求 config.conf）
            shutil.copyfile(config_path, exp_dir / "config.conf")
        else:
            _write_text(exp_dir / "config.conf", f"<config not found: {config_path}>\n")
    else:
        _write_text(exp_dir / "config.conf", "<none>\n")

    # 5) code_version.txt：git 信息（commit/branch/dirty）
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_dir))
    commit = _run(["git", "rev-parse", "HEAD"], cwd=str(repo_dir))
    status = _run(["git", "status", "--porcelain"], cwd=str(repo_dir))
    dirty = (status != "" and not status.startswith("<unavailable"))

    

    code_ver = [
        f"BRANCH: {branch}",
        f"COMMIT: {commit}",
        f"DIRTY: {dirty}",
    ]
    if dirty:
        code_ver += ["", "GIT_STATUS_PORCELAIN:", status]
    _write_text(exp_dir / "code_version.txt", "\n".join(code_ver) + "\n")


    # 6) paths.txt：代码路径/入口脚本/工作目录等（你说的“代码路径”）
    # 6) paths.txt：代码路径/入口脚本/工作目录等
    entry = str(code_entry) if code_entry else str(Path(sys.argv[0]).resolve())

    paths_lines = [
        f"RUN_AT: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"WORKDIR: {os.getcwd()}",
        f"EXP_DIR: {exp_dir}",
        f"ENTRY: {entry}",
        f"REPO_DIR: {repo_dir.resolve()}",
        f"PYTHON: {sys.executable}",
        f"PLATFORM: {platform.platform()}",
    ]

    paths_txt = exp_dir / "paths.txt"
    _write_text(paths_txt, "\n".join(paths_lines) + "\n")

    # 7) meta.txt：汇总
    meta = []
    meta.append("== COMMAND ==")
    meta.append(cmdline)
    meta.append("\n== CODE VERSION ==")
    meta.append("\n".join(code_ver))
    meta.append("\n== SEED ==")
    meta.append(str(seed))
    meta.append("\n== PATHS ==")
    meta.append("\n".join(paths_lines))
    meta.append("\n== ARGS (json file) ==")
    meta.append("args.json")
    meta.append("\n== CONFIG (copied) ==")
    meta.append("config.conf")
    _write_text(exp_dir / "meta.txt", "\n".join(meta) + "\n")

    return exp_dir / "meta.txt"


def _quote(s: str) -> str:
    if any(c in s for c in [" ", "\t", "\n", '"', "'"]):
        return '"' + s.replace('"', '\\"') + '"'
    return s
