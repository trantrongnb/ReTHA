"""Keep original JSON membership and TAMT's stochastic video preprocessing.

Class/video selection is without replacement as in TAMT. Per-episode CPU RNGs
make sampling and augmentation independent of model RNG consumption/workers.
Original validation/test augmentation is deliberately preserved.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from ..upstream import tamt_dataset
from ..checkpoint_io import file_sha256
from .frame_data import frame_files, read_frame_buffer


def derived_seed(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8],
                          "little") % (2**31 - 1)


@contextmanager
def cpu_rng(seed):
    py, np_state, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu)


def map_path(original, mappings):
    for mapping in sorted(mappings, key=lambda m: len(m["from"]), reverse=True):
        prefix = mapping["from"].rstrip("/")
        if original == prefix or original.startswith(prefix + "/"):
            return mapping["to"].rstrip("/") + original[len(prefix):]
    return original


class Split:
    def __init__(self, path, mappings=(), data_format="video", frame_root=None):
        self.path = Path(path)
        self.data_format = data_format
        if data_format not in ("video", "frames"):
            raise ValueError("Unknown data format")
        if data_format == "frames" and (not frame_root or mappings):
            raise ValueError("Frame split needs frame_root and no path_map")
        self.digest = file_sha256(path)
        data = json.loads(self.path.read_text())
        self.originals = data["image_names"]
        self.labels = data["image_labels"]
        if len(self.originals) != len(self.labels) or not self.originals:
            raise ValueError(f"Invalid split lengths: {path}")
        if len(set(self.originals)) != len(self.originals):
            raise ValueError(f"Repeated video in split: {path}")
        self.paths = ([str(Path(frame_root) / Path(p).parent.name / Path(p).stem)
                       for p in self.originals] if data_format == "frames"
                      else [map_path(p, mappings) for p in self.originals])
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("Path mapping merges different source videos")
        self.classes = sorted(set(self.labels))
        self.indices = [[i for i, y in enumerate(self.labels) if y == c] for c in self.classes]

    def available(self, path):
        if self.data_format == "video":
            return Path(path).is_file()
        try:
            return bool(frame_files(path))
        except (FileNotFoundError, ValueError):
            return False

    def validate(self, ways, shot, query, files=True):
        if len(self.classes) < ways or min(map(len, self.indices)) < shot + query:
            raise ValueError(f"{self.path}: insufficient classes/videos; no class filtering allowed")
        missing = [p for p in self.paths if not self.available(p)] if files else []
        if missing:
            if self.data_format == "frames":
                raise FileNotFoundError(
                    f"{self.path}: {len(missing)}/{len(self.paths)} frame directories unavailable "
                    f"or empty. Examples: {missing[:3]}. Expected frame_root/class/video_stem/*.jpg; "
                    "no missing video or class is silently skipped.")
            raise FileNotFoundError(
                f"{self.path}: {len(missing)}/{len(self.paths)} videos unavailable as files. "
                f"Examples: {missing[:3]}. Configure path_map to original videos; "
                "frame directories and substitute splits are not accepted.")

    def summary(self):
        return {"path": str(self.path), "sha256": self.digest,
                "data_format": self.data_format,
                "classes": len(self.classes), "videos": len(self.paths),
                "min_videos_per_class": min(map(len, self.indices)),
                "missing_files": sum(not self.available(p) for p in self.paths)}


def read_splits(cfg):
    splits = {name: Split(Path(cfg["split_dir"]) / (name + ".json"), cfg["path_map"],
                         cfg.get("data_format", "video"), cfg.get("frame_root"))
              for name in ("base", "val", "novel")}
    for a, b in (("base", "val"), ("base", "novel"), ("val", "novel")):
        if (set(splits[a].originals) & set(splits[b].originals)
                or set(splits[a].paths) & set(splits[b].paths)):
            raise ValueError(f"Video overlap between {a} and {b}")
    return splits


def decode_tamt(path, image_size, seed, data_format="video"):
    if data_format not in ("video", "frames"):
        raise ValueError("Unknown data format")
    original = tamt_dataset()

    class StrictVideo(original.VideoClsDataset):
        def load_video(self, *args, **kwargs):
            if data_format == "frames":
                return read_frame_buffer(path)
            result = super().load_video(*args, **kwargs)
            if len(result) == 0:
                raise RuntimeError(f"TAMT could not decode {path}; refusing infinite retry")
            return result

    with cpu_rng(seed):
        # Exactly source VideoClsDataset defaults, including mode='train' in eval.
        video = StrictVideo(image_size, samples=path).getitem()
    if tuple(video.shape) != (3, 16, image_size, image_size):
        raise RuntimeError(f"Unexpected decoded tensor {tuple(video.shape)} for {path}")
    return video


class EpisodeDataset(Dataset):
    def __init__(self, split, ways, shot, query, count, seed, stream,
                 image_size=112, epoch=0):
        split.validate(ways, shot, query, files=False)
        self.split, self.ways, self.shot, self.query = split, ways, shot, query
        self.count, self.seed, self.stream = count, seed, stream
        self.image_size, self.epoch = image_size, epoch

    def __len__(self):
        return self.count

    def record(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        seed = derived_seed(self.seed, self.stream, self.epoch, index)
        generator = torch.Generator().manual_seed(seed)
        classes = torch.randperm(len(self.split.classes), generator=generator)[:self.ways]
        rows = []
        for c in classes.tolist():
            pool = self.split.indices[c]
            pick = torch.randperm(len(pool), generator=generator)[:self.shot + self.query]
            rows.append([pool[i] for i in pick.tolist()])
        return {"episode": index, "seed": seed, "indices": rows,
                "labels": [self.split.classes[c] for c in classes.tolist()]}

    def __getitem__(self, index):
        record = self.record(index)
        video_rows = []
        for c, row in enumerate(record["indices"]):
            video_rows.append(torch.stack([
                decode_tamt(self.split.paths[i], self.image_size,
                            derived_seed(record["seed"], c, j), self.split.data_format)
                for j, i in enumerate(row)
            ]))
        return torch.stack(video_rows)

    def save_manifest(self, path):
        payload = {"version": 2, "sampling": "torch-randperm-per-episode-v1",
                   "split_sha256": self.split.digest, "seed": self.seed,
                   "stream": self.stream, "epoch": self.epoch,
                   "ways": self.ways, "shot": self.shot, "query": self.query,
                   "data_format": self.split.data_format,
                   "preprocessing": ("JPG-segment-random-16-v1-short-repeat-TAMT-spatial-train-all-splits"
                                     if self.split.data_format == "frames" else
                                     "TAMT-VideoClsDataset-original-train-mode-all-splits"),
                   "torch_version": str(torch.__version__),
                   "episodes": [self.record(i) for i in range(len(self))]}
        path = Path(path)
        if path.exists():
            if json.loads(path.read_text()) != payload:
                raise ValueError(f"Existing episode manifest differs: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, ensure_ascii=False))


def make_loader(cfg, split, stage, epoch=0):
    count = cfg[{"train": "train_episodes", "val": "val_episodes", "test": "test_episodes"}[stage]]
    dataset = EpisodeDataset(split, cfg["ways"], cfg["shot"], cfg["query"], count,
                             cfg["seed"], stage, cfg["encoder"]["image_size"], epoch)
    # Local generator avoids consuming model/dropout RNG when creating iterators.
    gen = torch.Generator().manual_seed(derived_seed(cfg["seed"], stage, epoch, "loader"))
    loader = DataLoader(dataset, batch_size=None, num_workers=cfg["workers"],
                        pin_memory=True, generator=gen)
    return dataset, loader
