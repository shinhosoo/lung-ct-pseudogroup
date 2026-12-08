r"""Input-order robustness of pseudo-group reconstruction.

The rows of the DINOv2 feature array (and the matching image IDs) are shuffled, the full reconstruction
(run_grouping.reconstruct) is repeated, and the result is compared with the unshuffled reconstruction by the
ARI and the number of image pairs whose together/apart status differs.

Example (repository root):

    python src/grouping/check_input_order.py --features-dir outputs/rebuilt/features/iq \
        --permutations 10 --output outputs/rebuilt/grouping/iq/input_order.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_grouping import load_features, reconstruct  # noqa: E402
from similarity import ReconstructionConfig  # noqa: E402


def labels_of(final_groups, image_ids):
    lab = {}
    for g, members in enumerate(final_groups):
        for m in members:
            lab[m] = g
    return np.array([lab[i] for i in image_ids])


def discordant_pairs(a, b):
    from collections import Counter
    n = lambda c: sum(v * (v - 1) // 2 for v in c.values())
    same_a, same_b, same_ab = n(Counter(a)), n(Counter(b)), n(Counter(zip(a, b)))
    return (same_a - same_ab) + (same_b - same_ab)  # pairs together in one result only


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", required=True, type=Path)
    ap.add_argument("--permutations", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)
    from sklearn.metrics import adjusted_rand_score

    features, image_ids, _, _ = load_features(args.features_dir)
    features = np.asarray(features)
    config = ReconstructionConfig()
    quiet = lambda *a, **k: None
    t0 = time.time()
    ref = labels_of(reconstruct(features, image_ids, config, log=quiet)[0], image_ids)
    print(f"reference: {len(set(ref))} groups ({time.time() - t0:.0f}s)", flush=True)
    rng = np.random.default_rng(args.seed)
    runs = []
    for k in range(1, args.permutations + 1):
        perm = rng.permutation(len(image_ids))
        ids = [image_ids[i] for i in perm]
        groups, _ = reconstruct(features[perm], ids, config, log=quiet)
        lab = labels_of(groups, image_ids)  # back in the original image order
        res = {"permutation": k, "groups": len(groups), "ari": float(adjusted_rand_score(ref, lab)),
               "discordant_pairs": int(discordant_pairs(ref, lab))}
        runs.append(res)
        print(f"permutation {k}: groups {res['groups']}, ARI {res['ari']:.4f}, discordant pairs {res['discordant_pairs']}", flush=True)
    out = {"images": len(image_ids), "reference_groups": int(len(set(ref))), "seed": args.seed, "runs": runs,
           "all_identical": all(r["ari"] == 1.0 and r["discordant_pairs"] == 0 for r in runs)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"all identical: {out['all_identical']}  -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
