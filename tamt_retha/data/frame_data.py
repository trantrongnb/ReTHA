"""Explicit JPG backend: original TAMT spatial augmentation, new temporal sampling.

Frames may already have been subsampled/resized/compressed before this loader.
This backend therefore does not claim equivalence to raw-video TAMT sampling.
"""
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
from PIL import Image


def natural_key(path):
    return tuple((0, int(s)) if s.isdigit() else (1, s.lower())
                 for s in re.split(r'(\d+)', path.name))


@lru_cache(maxsize=8192)
def frame_files(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f'Frame directory does not exist: {folder}')
    files = tuple(sorted((p for p in folder.iterdir()
                          if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg')),
                         key=natural_key))
    if not files:
        raise ValueError(f'Frame directory has no JPG images: {folder}')
    return files


def sample_frame_indices(length, segments=16):
    """One random frame per uniform segment; repeat in empty/short segments.

    Bounds are floor(i * length / segments). Short clips keep their full
    temporal extent, with repeated indices instead of discarded videos.
    Consumes the caller's scoped NumPy RNG, equally in train/val/test.
    """
    if length < 1 or segments < 1:
        raise ValueError('Frame/segment counts must be positive')
    bounds = np.arange(segments + 1, dtype=np.int64) * length // segments
    return [int(np.random.randint(lo, hi)) if hi > lo else min(int(lo), length - 1)
            for lo, hi in zip(bounds[:-1], bounds[1:])]


def read_frame_buffer(folder):
    files = frame_files(folder)
    indices = sample_frame_indices(len(files))
    decoded = {}
    for index in set(indices):
        path = files[index]
        try:
            with Image.open(path) as im:
                decoded[index] = np.asarray(im.convert('RGB')).copy()
        except (OSError, ValueError) as error:
            raise RuntimeError(f'Cannot decode JPG frame {path}: {error}') from error
    shapes = {im.shape for im in decoded.values()}
    if len(shapes) != 1:
        raise ValueError(f'Inconsistent frame sizes in {folder}: {shapes}')
    return np.stack([decoded[index] for index in indices])
