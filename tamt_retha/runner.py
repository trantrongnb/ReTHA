"""Shared train/evaluate runner; never adapts weights on novel support."""
from contextlib import nullcontext
from pathlib import Path
import json
import random
import time
import numpy as np
import torch
from .config import model_configs
from .checkpoint_io import (load_source, safe_load, atomic_save, rng_state,
                            restore_rng, file_sha256)
from .data.tamt_data import read_splits, make_loader
from .methods.episodic_retha import EpisodicReTHA
from .upstream import PROJECT, WORKSPACE


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def precision(device, amp):
    if amp == "none":
        return nullcontext()
    if device.type != "cuda":
        raise ValueError("Mixed precision requires CUDA; use --amp none for CPU")
    return torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


def build_model(cfg):
    if cfg["mode"] == "tamt":
        from .methods.tamt_baseline import TAMTBaseline
        enc = cfg["encoder"]
        if tuple(enc[k] for k in ("image_size", "frames", "dim", "depth", "heads")) != (112, 16, 384, 12, 6):
            raise ValueError("Original TAMT baseline supports source ViT-S/112 only")
        if cfg["amp"] != "none":
            raise ValueError("Original TAMT covariance baseline is validated in FP32 only")
        return TAMTBaseline(cfg["ways"], cfg["shot"], cfg["query"])
    return EpisodicReTHA(*model_configs(cfg))


def source_load(model, cfg):
    return (model.load_source(cfg["source_checkpoint"]) if cfg["mode"] == "tamt"
            else load_source(model.encoder, cfg["source_checkpoint"]))


def provenance():
    files = list((PROJECT / "tamt_retha").rglob("*.py"))
    files += [PROJECT / "train.py", PROJECT / "evaluate.py"]
    files += list((WORKSPACE / "TAMT/data").glob("*.py"))
    files += [WORKSPACE / "TAMT/network/VideoMAE.py",
              WORKSPACE / "TAMT/methods/template.py",
              WORKSPACE / "TAMT/methods/meta_deepbdc.py",
              WORKSPACE / "TAMT/methods/tools/MPNCOV.py",
              WORKSPACE / "ReTHA/retha/retha.py"]
    return {"torch": str(torch.__version__), "numpy": str(np.__version__),
            "files": {str(p.relative_to(WORKSPACE)): file_sha256(p) for p in files}}


def confidence(values):
    a = np.asarray(values, dtype=float)
    return {"mean_accuracy": float(a.mean()),
            "ci95": float(1.96 * a.std() / np.sqrt(len(a))), "episodes": len(a)}


def run_epoch(model, loader, cfg, device, optimizer=None, scaler=None, log_path=None):
    training = optimizer is not None
    model.train(training)
    losses, accuracies = [], []
    start = time.monotonic()
    for index, batch in enumerate(loader):
        batch = batch.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), precision(device, cfg["amp"]):
            loss, logits, labels = model.episode_loss(batch, cfg["shot"], cfg["query_chunk"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at episode {index}")
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f"Nonfinite gradient: {name}")
            scaler.step(optimizer)
            scaler.update()
        accuracy = float((logits.detach().argmax(1) == labels).float().mean()) * 100
        losses.append(float(loss.detach()))
        accuracies.append(accuracy)
        if log_path:
            with open(log_path, "a") as out:
                out.write(json.dumps({"episode": index, "accuracy": accuracy,
                                      "loss": losses[-1]}) + "\n")
        if index % 30 == 0:
            print(f"  episode {index + 1}/{len(loader)} "
                  f"loss={np.mean(losses):.4f} acc={np.mean(accuracies):.2f}", flush=True)
    summary = confidence(accuracies)
    summary.update(loss=float(np.mean(losses)), seconds=time.monotonic() - start)
    return summary, accuracies


def train(cfg, out, device="cuda", resume=None):
    device, out = torch.device(device), Path(out)
    if resume and Path(resume).resolve().parent != out.resolve():
        raise ValueError("Resume in the checkpoint's original run directory to retain best_model/history")
    splits = read_splits(cfg)
    for name in ("base", "val"):
        splits[name].validate(cfg["ways"], cfg["shot"], cfg["query"])
    if cfg["encoder"]["frames"] != 16 or cfg["encoder"]["image_size"] != 112:
        raise ValueError("Benchmark training retains TAMT's 16-frame, 112px source setup")
    if cfg["mode"] == "frozen":
        raise ValueError("Frozen mode is an inference baseline, not a trainable experiment")
    if out.exists() and any(out.iterdir()) and resume is None:
        raise FileExistsError(f"Run directory is not empty: {out}; use --resume or a new output")
    seed_everything(cfg["seed"])
    model = build_model(cfg)
    prov = provenance()
    split_hashes = {k: v.digest for k, v in splits.items()}
    saved = safe_load(resume) if resume else None
    if saved is not None:
        if saved.get("format") != 1 or saved["config"] != cfg:
            raise ValueError("Resume checkpoint/config mismatch")
        if saved["split_hashes"] != split_hashes or saved["provenance"] != prov:
            raise ValueError("Source code/runtime/splits changed since checkpoint; use a new run")
        model.load_state_dict(saved["model"], strict=True)
        source = saved["source"]
        history_path = out / "history.json"
        if history_path.exists() and len(json.loads(history_path.read_text())) > len(saved["history"]):
            raise ValueError("Resume would overwrite epochs newer than the checkpoint")
    else:
        source = source_load(model, cfg)
    model.to(device)
    params = model.trainable_parameters()
    if not params:
        raise ValueError("No trainable adaptation parameters")
    print(f"Trainable parameters: {sum(p.numel() for p in params):,}", flush=True)
    optimizer = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["scheduler_tmax"], eta_min=cfg["eta_min"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and cfg["amp"] == "fp16")
    start, best, history = 0, -float("inf"), []
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"], device)
        start, best, history = saved["epoch"] + 1, saved["best_accuracy"], saved["history"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    for epoch in range(start, cfg["epochs"]):
        print(f"Epoch {epoch + 1}/{cfg['epochs']}", flush=True)
        ds, loader = make_loader(cfg, splits["base"], "train", epoch)
        ds.save_manifest(out / "episodes" / f"train_{epoch:04d}.json")
        train_log = out / f"train_{epoch:04d}.jsonl"
        train_log.write_text("")
        tr, _ = run_epoch(model, loader, cfg, device, optimizer, scaler, train_log)
        ds, loader = make_loader(cfg, splits["val"], "val", epoch)
        ds.save_manifest(out / "episodes" / f"val_{epoch:04d}.json")
        val_log = out / f"val_{epoch:04d}.jsonl"
        val_log.write_text("")
        va, _ = run_epoch(model, loader, cfg, device, log_path=val_log)
        improved = va["mean_accuracy"] > best
        best = max(best, va["mean_accuracy"])
        history.append({"epoch": epoch, "train": tr, "val": va, "lr": optimizer.param_groups[0]["lr"]})
        scheduler.step()
        payload = {"format": 1, "config": cfg, "epoch": epoch, "model": model.state_dict(),
                   "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                   "scaler": scaler.state_dict(), "rng": rng_state(device), "history": history,
                   "best_accuracy": best, "source": source,
                   "split_hashes": split_hashes, "provenance": prov}
        atomic_save(payload, out / "last_model.pt")
        if improved:
            atomic_save(payload, out / "best_model.pt")
        if epoch % cfg["save_freq"] == 0:
            atomic_save(payload, out / f"epoch_{epoch:04d}.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
        print(f"  train={tr['mean_accuracy']:.2f} val={va['mean_accuracy']:.2f} "
              f"best={best:.2f}", flush=True)
    return history


def evaluate(cfg, checkpoint, out, device="cuda"):
    device, out = torch.device(device), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Evaluation directory is not empty: {out}")
    splits = read_splits(cfg)
    splits["novel"].validate(cfg["ways"], cfg["shot"], cfg["query"])
    seed_everything(cfg["seed"])
    model = build_model(cfg)
    saved = safe_load(checkpoint) if checkpoint else None
    if saved is not None:
        if saved.get("format") != 1:
            raise ValueError("Expected an integrated training checkpoint")
        for key in ("dataset", "shot", "ways", "query", "encoder", "retha", "mode",
                    "split_dir", "path_map", "data_format", "frame_root"):
            if saved["config"][key] != cfg[key]:
                raise ValueError(f"Evaluation/checkpoint mismatch: {key}")
        if saved["split_hashes"] != {k: v.digest for k, v in splits.items()}:
            raise ValueError("Dataset split changed after training")
        if saved["provenance"]["files"] != provenance()["files"]:
            raise ValueError("Implementation changed after training; restore the recorded source revision")
        model.load_state_dict(saved["model"], strict=True)
        source = saved["source"]
    else:
        if cfg["mode"] != "frozen":
            raise ValueError("An adapted checkpoint is required unless mode=frozen")
        source = source_load(model, cfg)
    model.to(device).eval()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    repetitions, all_accuracy = [], []
    for repeat in range(cfg["test_repeats"]):
        ds, loader = make_loader(cfg, splits["novel"], "test", repeat)
        ds.save_manifest(out / "episodes" / f"test_{repeat:02d}.json")
        result, accuracies = run_epoch(model, loader, cfg, device,
                                      log_path=out / f"test_{repeat:02d}.jsonl")
        repetitions.append(result)
        all_accuracy.extend(accuracies)
        print(f"Repeat {repeat + 1}: {result}", flush=True)
    report = {"repetitions": repetitions,
              "mean_accuracy": float(np.mean(all_accuracy)),
              "total_episodes": len(all_accuracy), "source": source,
              "checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
              "checkpoint_sha256": file_sha256(checkpoint) if checkpoint else None,
              "provenance": provenance()}
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    return report
