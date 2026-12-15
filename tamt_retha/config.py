"""Explicit dataset protocol, model settings and config-relative paths."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import json
from .models.videomae import EncoderConfig
from .models.retha_tokens import ReTHAConfig

DEFAULTS = {
    "dataset": "hmdb51", "shot": 5, "ways": 5, "query": 12, "seed": 1,
    "epochs": 30, "train_episodes": 600, "val_episodes": 300,
    "test_episodes": 2000, "test_repeats": 5, "lr": 1e-3, "weight_decay": 5e-4,
    "scheduler_tmax": 80, "eta_min": 1e-7, "save_freq": 10,
    "workers": 4, "query_chunk": 4, "amp": "none", "mode": "full",
    "path_map": [], "data_format": "video", "frame_root": None,
    "encoder": asdict(EncoderConfig()), "retha": asdict(ReTHAConfig()),
}


def read_config(path, **overrides):
    path = Path(path).resolve()
    supplied = json.loads(path.read_text())
    unknown = set(supplied) - set(DEFAULTS) - {"split_dir", "source_checkpoint"}
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    cfg = deepcopy(DEFAULTS)
    for k, v in supplied.items():
        if k in ("encoder", "retha"):
            cfg[k].update(v)
        else:
            cfg[k] = v
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    for key in ("split_dir", "source_checkpoint"):
        if key not in cfg:
            raise ValueError(f"Missing {key}")
        cfg[key] = str((path.parent / cfg[key]).resolve())
    cfg["path_map"] = [
        {"from": m["from"].rstrip("/"),
         "to": str((path.parent / m["to"]).resolve())}
        for m in cfg["path_map"]
    ]
    if cfg["data_format"] not in ("video", "frames"):
        raise ValueError("data_format must be video or frames")
    if cfg["frame_root"]:
        cfg["frame_root"] = str((path.parent / cfg["frame_root"]).resolve())
    if cfg["data_format"] == "frames":
        if not cfg["frame_root"] or cfg["path_map"]:
            raise ValueError("frames mode needs frame_root and empty path_map; maps class/video-stem directly")
    elif cfg["frame_root"]:
        raise ValueError("frame_root is only applicable to data_format=frames")
    if cfg["shot"] not in (1, 5) or cfg["ways"] != 5:
        raise ValueError("Benchmark configs require 5-way 1-shot or 5-shot")
    for key in ("query", "epochs", "train_episodes", "val_episodes", "test_episodes",
                "test_repeats", "query_chunk", "save_freq", "scheduler_tmax"):
        if cfg[key] < 1:
            raise ValueError(f"{key} must be positive")
    if cfg["workers"] < 0 or cfg["lr"] <= 0 or cfg["weight_decay"] < 0:
        raise ValueError("Invalid loader/optimizer settings")
    if cfg["amp"] not in ("none", "bf16", "fp16"):
        raise ValueError("amp must be none, bf16 or fp16")
    if cfg["mode"] not in ("full", "lora_only", "retha_only", "frozen", "tamt"):
        raise ValueError("Unknown experiment mode")
    # Reject unknown model fields now, rather than after data loading.
    EncoderConfig(**cfg["encoder"])
    ReTHAConfig(**cfg["retha"])
    cfg = json.loads(json.dumps(cfg))  # normalize tuples for checkpoint comparisons
    return cfg


def model_configs(cfg):
    enc = deepcopy(cfg["encoder"])
    retha = deepcopy(cfg["retha"])
    enc["use_lora"] = cfg["mode"] in ("full", "lora_only")
    if cfg["mode"] in ("lora_only", "frozen"):
        retha["mode"] = "off"
    retha["layers"] = tuple(retha["layers"])
    return EncoderConfig(**enc), ReTHAConfig(**retha)
