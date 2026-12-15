"""Strict source loading and atomic, weights-only-readable run checkpoints."""
import hashlib
import importlib
from pathlib import Path
import os
import random
import tempfile
import numpy as np
import torch


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_load(path):
    scalar = importlib.import_module("numpy.core.multiarray").scalar
    allowed = [(scalar, "numpy.core.multiarray.scalar"),
               (scalar, "numpy._core.multiarray.scalar"), np.dtype,
               type(np.dtype("float64")), type(np.dtype("float32"))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


def load_source(encoder, path):
    checkpoint = safe_load(path)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("module"), dict):
        raise ValueError("Expected a source VideoMAE checkpoint with a 'module' state dict")
    source = checkpoint["module"]
    expected = {k: v for k, v in encoder.state_dict().items() if ".lora." not in k}
    ignored = {"head.weight", "head.bias"}
    missing = set(expected) - set(source)
    unexpected = set(source) - set(expected) - ignored
    shapes = {k: (tuple(source[k].shape), tuple(v.shape))
              for k, v in expected.items() if k in source and source[k].shape != v.shape}
    if missing or unexpected or shapes:
        raise ValueError(f"Source mismatch: missing={sorted(missing)}, "
                         f"unexpected={sorted(unexpected)}, shapes={shapes}")
    if "head.weight" in source and source["head.weight"].shape != (364, encoder.cfg.dim):
        raise ValueError("Source classifier must have 364 classes and match encoder dimension")
    if "head.bias" in source and source["head.bias"].shape != (364,):
        raise ValueError("Source head bias must have 364 classes")
    result = encoder.load_state_dict({k: source[k] for k in expected}, strict=False)
    if result.unexpected_keys or any(".lora." not in k for k in result.missing_keys):
        raise RuntimeError(f"Unexpected load result: {result}")
    return {"path": str(Path(path).resolve()), "sha256": file_sha256(path),
            "encoder_tensors": len(expected), "ignored_keys": sorted(set(source) & ignored)}


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def rng_state(device):
    n = np.random.get_state()
    return {"python": random.getstate(), "numpy": [n[0], n[1].tolist(), n[2], n[3], n[4]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
