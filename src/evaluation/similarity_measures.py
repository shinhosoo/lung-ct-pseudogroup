"""Test-by-train similarity matrices and cross-split similarity statistics.

Statistics:
  HSR_tau        share of test images whose MaxSim reaches the threshold
  MaxSim         max similarity of each test image to the training set. Median, mean, p95
  Cliff's delta  (#(x > y) - #(x < y)) / (n_x n_y), x = image-level MaxSim, y = group-level MaxSim
  Mutual-NN      share of test images i with i*(j*(i)) = i. MutualNN-HSR at tau in {0.90, 0.95, 0.97}

Representations:
  dinov2_patch   "Patch-level feature" / "DINOv2 cosine similarity" [>= 0.98]
                 Median over positions of the same-position patch cosine, computed exactly as
                 patch_median in grouping/similarity.py (3x3 average pooling, L2 normalization of
                 the DINOv2 layer-8 patch features from extraction.py).
  resnet50       "Global-level feature" / "ResNet50 cosine similarity" [>= 0.98]
                 Cosine of ImageNet ResNet50 global-average-pooled features.
                 Keras ResNet50 with Keras preprocessing at 224 px.
  phash          "pHash Hamming distance <= 5". Similarity 1 - d/64 (imagehash.phash, 64 bits)
  ssim           "SSIM >= 0.95". Grayscale, resized to
                 --ssim-size (default 224), skimage structural_similarity with --ssim-window
                 (default 7, skimage's default).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path(__file__).resolve().parents[1]
if str(SRC / "grouping") not in sys.path:
    sys.path.insert(0, str(SRC / "grouping"))

THRESHOLDS = {"dinov2_patch": 0.98, "resnet50": 0.98, "phash": 1.0 - 5.0 / 64.0, "ssim": 0.95}
MNN_THRESHOLDS = (0.90, 0.95, 0.97)


# Statistics
def maxsim(sim) -> np.ndarray:
    sim = np.asarray(sim, dtype=np.float64)
    if sim.ndim != 2 or 0 in sim.shape:
        raise ValueError("Expected a non-empty [n_test, n_train] matrix")
    return sim.max(axis=1)


def hsr(sim, threshold: float) -> float:
    return float(np.mean(maxsim(sim) >= threshold - 1e-12))


def maxsim_summary(sim) -> dict:
    m = maxsim(sim)
    return {"median": float(np.median(m)), "mean": float(np.mean(m)), "p95": float(np.percentile(m, 95))}


def cliffs_delta(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.sort(np.asarray(y, dtype=np.float64))
    greater = np.searchsorted(y, x, side="left").sum()
    less = (len(y) - np.searchsorted(y, x, side="right")).sum()
    return float((greater - less) / (len(x) * len(y)))


def mutual_nn_stats(sim, thresholds=MNN_THRESHOLDS) -> dict:
    sim = np.asarray(sim, dtype=np.float64)
    nearest_train = sim.argmax(axis=1)
    nearest_test = sim.argmax(axis=0)
    mask = nearest_test[nearest_train] == np.arange(sim.shape[0])
    m = sim.max(axis=1)
    out = {"overall": float(mask.mean())}
    for t in thresholds:
        out[f"hsr@{t:.2f}"] = float(np.mean(mask & (m >= t - 1e-12)))
    return out


def summarize(sim, threshold: float) -> dict:
    return {"n_test": int(np.shape(sim)[0]), "n_train": int(np.shape(sim)[1]),
            "hsr": hsr(sim, threshold), **maxsim_summary(sim), "mutual_nn": mutual_nn_stats(sim)}


# Representations
class DinoPatch:
    """Same-position patch-median similarity from extraction.py output (grouping/similarity.py)."""

    def __init__(self, features_dir: Path, layer: int = 8, window: int = 3):
        from similarity import average_pool_grid, l2_normalize

        with np.load(Path(features_dir) / f"patch_layer_{layer}.npz") as data:
            feats = data["features"]
        with (Path(features_dir) / "image_index.csv").open(encoding="utf-8-sig") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["image_index"]))
        self.index = {r["image_path"].replace("\\", "/"): k for k, r in enumerate(rows)}
        pooled = np.empty((len(feats), (feats.shape[1] - window + 1) * (feats.shape[2] - window + 1), feats.shape[3]),
                          dtype=np.float32)
        for s in range(0, len(feats), 64):  # pool in chunks to bound memory
            p = l2_normalize(average_pool_grid(feats[s:s + 64], window))
            pooled[s:s + 64] = p.reshape(len(p), -1, p.shape[-1])
        self.pooled = pooled

    def matrix(self, test_paths, train_paths) -> np.ndarray:
        te = np.array([self.index[p] for p in test_paths])
        tr = self.pooled[[self.index[p] for p in train_paths]]
        out = np.empty((len(te), len(tr)), dtype=np.float32)
        for a, i in enumerate(te):
            out[a] = np.median(np.einsum("pc,npc->np", self.pooled[i], tr, optimize=True), axis=1)
        return out


class ResNet50Global:
    def __init__(self, root: Path, weights: str = "imagenet", size: int = 224, batch: int = 32):
        import tensorflow as tf

        self.tf, self.root, self.size, self.batch = tf, Path(root), size, batch
        self.model = tf.keras.applications.ResNet50(include_top=False, weights=weights, pooling="avg",
                                                    input_shape=(size, size, 3))
        self.cache: dict[str, np.ndarray] = {}

    def _embed(self, paths):
        todo = [p for p in dict.fromkeys(paths) if p not in self.cache]
        pre = self.tf.keras.applications.resnet50.preprocess_input
        for s in range(0, len(todo), self.batch):
            chunk = todo[s:s + self.batch]
            x = np.stack([np.asarray(Image.open(self.root / p).convert("RGB").resize((self.size, self.size)),
                                     dtype=np.float32) for p in chunk])
            f = self.model(pre(x), training=False).numpy()
            f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
            self.cache.update(zip(chunk, f))
        return np.stack([self.cache[p] for p in paths])

    def matrix(self, test_paths, train_paths) -> np.ndarray:
        return self._embed(test_paths) @ self._embed(train_paths).T


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    m = np.arange(n)[None, :]
    return 2.0 * np.cos(np.pi * k * (2 * m + 1) / (2 * n))


class PHash:
    """imagehash.phash: grayscale, LANCZOS 32x32, 2D DCT-II, 8x8 low-frequency block > median."""

    def __init__(self, root: Path):
        self.root, self.cache, self.d = Path(root), {}, _dct_matrix(32)

    def bits(self, p):
        if p not in self.cache:
            with Image.open(self.root / p) as im:
                px = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
            low = (self.d @ px @ self.d.T)[:8, :8]
            self.cache[p] = (low > np.median(low)).reshape(-1)
        return self.cache[p]

    def matrix(self, test_paths, train_paths) -> np.ndarray:
        a = np.stack([self.bits(p) for p in test_paths]).astype(np.int32)
        b = np.stack([self.bits(p) for p in train_paths]).astype(np.int32)
        return (a @ b.T + (1 - a) @ (1 - b).T) / 64.0


class SSIM:
    def __init__(self, root: Path, size: int = 224, window: int = 7):
        self.root, self.size, self.window, self.cache = Path(root), size, window, {}

    def img(self, p):
        if p not in self.cache:
            with Image.open(self.root / p) as im:
                self.cache[p] = np.asarray(im.convert("L").resize((self.size, self.size), Image.BILINEAR), dtype=np.float64)
        return self.cache[p]

    def matrix(self, test_paths, train_paths) -> np.ndarray:
        from skimage.metrics import structural_similarity

        out = np.empty((len(test_paths), len(train_paths)), dtype=np.float32)
        tr = [self.img(p) for p in train_paths]
        for a, p in enumerate(test_paths):
            x = self.img(p)
            out[a] = [structural_similarity(x, y, win_size=self.window, data_range=255.0) for y in tr]
        return out


def read_split(split_dir: Path, part: str) -> list[str]:
    with (Path(split_dir) / f"{part}.csv").open(encoding="utf-8-sig") as f:
        return [r["relative_path"].replace("\\", "/") for r in csv.DictReader(f)]


def save(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
