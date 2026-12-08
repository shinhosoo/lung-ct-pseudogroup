"""External evaluation on LIDC-IDRI of models trained on IQ-OTH/NCCD.

Accuracy, Macro-F1, Weighted-F1, Macro-Precision and Macro-Recall with 95% confidence intervals from a
case-level cluster bootstrap (--replicates).
The trained models are applied without retraining.

Model sources:
  --run-dir   an output folder of train_keras_cached.py:
              run_config.json + best.weights.h5 (+ image_only_head.npz for image_only)
  --keras-model   a best_model.keras file from train_baseline_cnn.py (e.g. the ResNet50 baseline)

The leave-one-out context (zero vector for singletons) comes from the pseudo-groups reconstructed on
LIDC-IDRI without labels or case IDs (run_grouping.py output, --lidc-assignments). --context-from case uses
the reference cases instead.

Labels: the top-level folder (Benign / Malignant / Normal cases). Case: the first two folders.

Example:

    python src/classification_keras/evaluate_external.py         --run-dir outputs/keras/split1_full_s0         --lidc-root /path/to/LIDC-IDRI         --lidc-assignments outputs/grouping_lidc/pseudo_group_assignments.csv         --imagenet-weights resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5         --output-dir outputs/external/ours_s0
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
for p in (SRC, SRC / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from classification_keras import keras_gated_training as K  # noqa: E402
from classification_keras.schema import ImageRecord  # noqa: E402
from classification_keras.train_keras_cached import head_logits  # noqa: E402
from cluster_bootstrap import cluster_bootstrap  # noqa: E402

CLASSES = ("Benign", "Malignant", "Normal")


def class_of(rel: str) -> int:
    top = rel.split("/")[0].lower()
    for k, name in enumerate(("ben", "mal", "nor")):
        if top.startswith(name):
            return k
    raise ValueError(f"Unknown class folder in {rel!r}")


def lidc_records(assignments: Path, root: Path, context_from: str):
    with assignments.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    col = "dataset_relative_path" if "dataset_relative_path" in rows[0] else "image_path"
    recs = []
    for r in rows:
        rel = r[col].replace("\\", "/")
        case = "/".join(rel.split("/")[:2])
        group = case if context_from == "case" else r["pseudo_group_id"]
        recs.append(ImageRecord(image_id=r["image_id"], image_path=str(root / rel), label_index=class_of(rel),
                                group_id=group, relative_path=rel))
    return recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", type=Path)
    src.add_argument("--keras-model", type=Path)
    ap.add_argument("--lidc-root", required=True, type=Path)
    ap.add_argument("--lidc-assignments", required=True, type=Path)
    ap.add_argument("--context-from", choices=["pseudo_group", "case"], default="pseudo_group")
    ap.add_argument("--imagenet-weights", type=Path, default=None,
                    help="Keras ResNet50 notop .h5 (only to build the model before loading the trained weights).")
    ap.add_argument("--replicates", type=int, default=2_000)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    ap.add_argument("--output-dir", required=True, type=Path)
    args = ap.parse_args(argv)

    import tensorflow as tf

    recs = lidc_records(args.lidc_assignments, args.lidc_root, args.context_from)
    labels = np.array([r.label_index for r in recs])
    size = 224

    if args.keras_model:
        model = tf.keras.models.load_model(args.keras_model, compile=False)
        size = int(model.input_shape[1])
        x = np.stack([K._load_image(r, size, lambda a: a) for r in recs]).astype(np.float32)
        probs = tf.nn.softmax(model.predict(x, batch_size=32, verbose=0), axis=1).numpy()
        variant = "baseline"
    else:
        cfg_d = json.loads((args.run_dir / "run_config.json").read_text())
        variant = cfg_d.pop("variant", "full")
        cfg_d.pop("runner", None)
        if args.imagenet_weights:
            cfg_d["imagenet_weights"] = str(args.imagenet_weights)
        cfg = K.KerasGatedConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg_d.items()
                                    if k in K.KerasGatedConfig.__dataclass_fields__})
        backbone, _ = K._build_backbone(tf, cfg)
        model = K._build_model(tf, backbone, cfg)
        model((tf.zeros((2, cfg.image_size, cfg.image_size, 3)), tf.constant([0, 0], dtype=tf.int32)), training=False)
        model.load_weights(str(args.run_dir / "best.weights.h5"))
        extra = None
        if variant == "image_only":
            extra = {"hidden": tf.keras.layers.Dense(cfg.hidden_dim, activation="relu"), "out": tf.keras.layers.Dense(3)}
            extra["out"](extra["hidden"](tf.zeros((1, 2048))))
            saved = np.load(args.run_dir / "image_only_head.npz")
            for w, key in zip([w for layer in extra.values() for w in layer.weights], saved.files):
                w.assign(saved[key])
        pre = tf.keras.applications.resnet50.preprocess_input
        feats = np.concatenate([backbone(np.stack([K._load_image(r, cfg.image_size, pre) for r in recs[s:s + 32]]),
                                         training=False).numpy() for s in range(0, len(recs), 32)])
        pos = {r.image_id: k for k, r in enumerate(recs)}
        groups = {}
        for r in recs:
            groups.setdefault(r.group_id, []).append(r)
        probs = np.zeros((len(recs), 3), dtype=np.float32)
        rng = random.Random(cfg.seed + 2)
        for members in groups.values():  # one pack per group: leave-one-out context over the whole group
            idx = [pos[r.image_id] for r in members]
            rc = None
            if variant == "random_context":
                k = len(members) - 1
                pool = [pos[r.image_id] for r in recs if r.group_id != members[0].group_id]
                rc = tf.constant(np.stack([feats[rng.sample(pool, k)].mean(0) if k > 0 else np.zeros(2048, np.float32)
                                           for _ in members]))
            logits = head_logits(tf, model, tf.constant(feats[idx]), np.zeros(len(idx), np.int32), False,
                                 variant=variant, extra=extra, random_ctx=rc)
            probs[idx] = tf.nn.softmax(logits, axis=1).numpy()

    pred = probs.argmax(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "lidc_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "relative_path", "true_label", "predicted_label"] + [f"prob_{c}" for c in CLASSES])
        for r, t, p, pr in zip(recs, labels, pred, probs):
            w.writerow([r.image_id, r.relative_path, CLASSES[t], CLASSES[p]] + [f"{v:.6f}" for v in pr])
    cases = ["/".join(r.relative_path.split("/")[:2]) for r in recs]
    res = cluster_bootstrap([CLASSES[t] for t in labels], [CLASSES[p] for p in pred], cases,
                            args.replicates, args.bootstrap_seed)
    res.update({"variant": variant, "context_from": args.context_from,
                "source": str(args.run_dir or args.keras_model)})
    (args.output_dir / "external_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for m, v in res["metrics"].items():
        print(f"  {m:16s} {v['point']:.4f}  95% CI [{v['low']:.4f}, {v['high']:.4f}]")
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
