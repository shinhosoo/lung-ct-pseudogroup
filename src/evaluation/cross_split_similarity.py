r"""Cross-split similarity under an image-level and a group-disjoint (or case-disjoint) partition.

For every representation and both partitions, the test-by-train similarity matrix of one split is computed
and HSR, MaxSim (median, mean, 95th percentile), Mutual-NN and MutualNN-HSR are reported. Cliff's delta
compares the two MaxSim distributions. The representations are defined in similarity_measures.py.

    python src/evaluation/cross_split_similarity.py --image-split outputs/partition/splits/iq_image/split1 \
        --group-split grouping_and_splits/splits_released/split1 --image-root "data/The IQ-OTHNCCD lung cancer dataset" \
        --dinov2-features outputs/partition/features/iq --representations dinov2_patch resnet50 phash ssim \
        --output outputs/partition/similarity/iq.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import similarity_measures as S  # noqa: E402


def build(name, args):
    if name == "dinov2_patch":
        if not args.dinov2_features:
            raise SystemExit("--dinov2-features is required for dinov2_patch")
        return S.DinoPatch(args.dinov2_features)
    if name == "resnet50":
        return S.ResNet50Global(args.image_root, args.resnet_weights)
    if name == "phash":
        return S.PHash(args.image_root)
    if name == "ssim":
        return S.SSIM(args.image_root, args.ssim_size, args.ssim_window)
    raise SystemExit(f"unknown representation {name}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--image-split", required=True, type=Path, help="Folder with train.csv and test.csv (image-level).")
    p.add_argument("--group-split", required=True, type=Path, help="Folder with train.csv and test.csv (group/case).")
    p.add_argument("--image-root", required=True, type=Path)
    p.add_argument("--representations", nargs="+", default=["phash"],
                   choices=["dinov2_patch", "resnet50", "phash", "ssim"])
    p.add_argument("--dinov2-features", type=Path, default=None, help="Output folder of run_extraction.py.")
    p.add_argument("--resnet-weights", default="imagenet", help="'imagenet' or a Keras ResNet50 notop .h5 file.")
    p.add_argument("--ssim-size", type=int, default=224)
    p.add_argument("--ssim-window", type=int, default=7)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)

    splits = {"image_level": args.image_split, "group_level": args.group_split}
    result = {"splits": {k: str(v) for k, v in splits.items()}, "thresholds": S.THRESHOLDS, "representations": {}}
    for name in args.representations:
        start = time.time()
        rep = build(name, args)
        res, maxsims = {}, {}
        for level, d in splits.items():
            sim = rep.matrix(S.read_split(d, "test"), S.read_split(d, "train"))
            res[level] = S.summarize(sim, S.THRESHOLDS[name])
            maxsims[level] = S.maxsim(sim)
        res["cliffs_delta"] = S.cliffs_delta(maxsims["image_level"], maxsims["group_level"])
        result["representations"][name] = res
        il, gl = res["image_level"], res["group_level"]
        print(f"{name:13s} HSR {100*il['hsr']:6.2f}% -> {100*gl['hsr']:6.2f}%   MaxSim median {il['median']:.4f} -> "
              f"{gl['median']:.4f}   Cliff's delta {res['cliffs_delta']:.3f}   Mutual-NN {100*il['mutual_nn']['overall']:.2f}% -> "
              f"{100*gl['mutual_nn']['overall']:.2f}%   ({time.time()-start:.0f}s)", flush=True)
    if args.ssim_size and "ssim" in args.representations:
        result["ssim_settings"] = {"size": args.ssim_size, "window": args.ssim_window, "grayscale": True}
    S.save(args.output, result)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
