"""Training loop of train_keras.py with the frozen part of the backbone computed once.

keras_gated_training.train() runs every image of a pack through the whole ResNet50
under a GradientTape. A single pseudo-group of 36 images then needs more than 6 GB of
RAM, which ends the run on smaller machines. Everything before conv5_block3 is frozen,
runs with training=False (BatchNorm in inference mode) and sees no augmentation, so its
output is a fixed function of the image. This script computes that output
(conv5_block2_out, 7 x 7 x 2048) once per image and then runs the training
loop on it: conv5_block3 -> global average pooling -> leave-one-out context ->
gate -> classifier, with the same model objects and weights.

Identical to keras_gated_training.train():
  * model and weights built by _build_backbone/_build_model after the
    _seed_everything (same initial weights).
  * packs from _make_group_packs (same rng, same order).
  * two Adam optimizers (backbone 1e-5, head 1e-4), learning-rate reduction x0.2
    after reduce_lr_patience epochs without improvement (floor 1e-7), early stopping,
    best checkpoint by validation loss.
  * loss: per-image sparse categorical cross-entropy, optional class weights,
    reduce_mean. Validation/test loss: sum / count.
  * metrics from _metrics. Prediction rows from
    prediction_row. Output files test_metrics.json and test_predictions.csv.

Differences: random dropout masks are drawn in a different graph, so runs are not
bit-identical to train_keras.py. Run with --check-equivalence to compare the
cached features with the full backbone.

Variants (--variant):
  full            gated leave-one-out context (default)
  image_only      target features (2048) -> Dense(256, relu) -> Dropout -> Dense(3). No context
  no_gate         concat(target, leave-one-out context) -> hidden and output layers of the full model. No gate
  random_context  context = mean of K random images of the same subset outside the target's
                  pseudo-group, K = number of other members of the target's group (a singleton
                  gets a zero context, as in the full model). Gate and head of the full model.
                  Approximation: the random-context features are taken from a table computed
                  with the current weights at the start of each epoch (training) or at
                  evaluation time, without gradients through the random-context pathway.

Usage: the same options as train_keras.py, plus --cache-dir, --check-equivalence and --variant.
"""

from __future__ import annotations

import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from classification_keras import keras_gated_training as K  # noqa: E402
from classification_keras.schema import audit_splits, read_split_csv  # noqa: E402
from classification_keras.metrics import prediction_row  # noqa: E402

TAIL_LAYERS = ("conv5_block3_1_conv", "conv5_block3_1_bn", "conv5_block3_1_relu",
               "conv5_block3_2_conv", "conv5_block3_2_bn", "conv5_block3_2_relu",
               "conv5_block3_3_conv", "conv5_block3_3_bn")
SPLIT1_BALANCED_CLASS_WEIGHTS = (3.0934959349593494, 0.645462256149279, 0.8869463869463869)


def make_trunk_and_tail(tf, backbone):
    trunk = tf.keras.Model(backbone.input, backbone.get_layer("conv5_block2_out").output, name="frozen_trunk")
    layers = {name: backbone.get_layer(name) for name in TAIL_LAYERS}
    add, out, pool = (backbone.get_layer(n) for n in ("conv5_block3_add", "conv5_block3_out", "avg_pool"))

    def tail(maps):
        h = maps
        for name in TAIL_LAYERS:
            h = layers[name](h, training=False) if name.endswith("_bn") else layers[name](h)
        return pool(out(add([maps, h])))

    return trunk, tail


def head_logits(tf, model, target_features, group_indices, training, variant="full", extra=None, random_ctx=None):
    """Body of KerasGatedContextClassifier.call after the backbone (plus ablation variants)."""
    if variant == "image_only":
        return extra["out"](model.dropout(extra["hidden"](target_features), training=training))
    if variant == "random_context":
        alpha = tf.sigmoid(model.gate(tf.concat((target_features, random_ctx), axis=1)))
        fused = tf.concat((target_features, alpha * random_ctx), axis=1)
        return model.output_layer(model.dropout(model.hidden(fused), training=training))
    group_indices = tf.cast(group_indices, tf.int32)
    group_count = tf.reduce_max(group_indices) + 1
    sums = tf.math.unsorted_segment_sum(target_features, group_indices, group_count)
    counts = tf.math.unsorted_segment_sum(tf.ones_like(group_indices, dtype=target_features.dtype),
                                          group_indices, group_count)
    other_sums = tf.gather(sums, group_indices) - target_features
    other_counts = tf.gather(counts, group_indices) - 1.0
    context = tf.math.divide_no_nan(other_sums, tf.expand_dims(other_counts, axis=1))
    if variant == "no_gate":
        fused = tf.concat((target_features, context), axis=1)
        return model.output_layer(model.dropout(model.hidden(fused), training=training))
    alpha = tf.sigmoid(model.gate(tf.concat((target_features, context), axis=1)))
    fused = tf.concat((target_features, alpha * context), axis=1)
    hidden = model.dropout(model.hidden(fused), training=training)
    return model.output_layer(hidden)


def cache_maps(tf, trunk, records, config, cache_file: Path):
    store = {}
    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=False)
        store = dict(zip(data["paths"].tolist(), data["maps"]))
    todo = [r for r in records if r.image_path not in store]
    preprocess = tf.keras.applications.resnet50.preprocess_input
    for start in range(0, len(todo), 16):
        chunk = todo[start:start + 16]
        images = np.stack([K._load_image(r, config.image_size, preprocess) for r in chunk])
        maps = trunk(images, training=False).numpy()
        store.update({r.image_path: m for r, m in zip(chunk, maps)})
        print(f"  cached {min(start + 16, len(todo))}/{len(todo)}", end="\r", flush=True)
    if todo:
        print()
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        paths = sorted(store)
        np.savez(cache_file, paths=np.asarray(paths), maps=np.stack([store[p] for p in paths]))
    return store


def run(config, cache_dir: Path, check: bool, variant: str = "full"):
    import tensorflow as tf

    K._seed_everything(tf, config.seed)
    out_dir = Path(config.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(config.dataset_root)
    train_r = read_split_csv(Path(config.train_csv), root, config.verify_images)
    val_r = read_split_csv(Path(config.val_csv), root, config.verify_images)
    test_r = read_split_csv(Path(config.test_csv), root, config.verify_images)
    K._write_json(out_dir / "run_config.json", {**asdict(config), "runner": "train_keras_cached.py", "variant": variant})
    K._write_json(out_dir / "full_split_audit.json", audit_splits({"train": train_r, "val": val_r, "test": test_r}))

    backbone, trainable_layers = K._build_backbone(tf, config)
    model = K._build_model(tf, backbone, config)
    model((tf.zeros((2, config.image_size, config.image_size, 3)), tf.constant([0, 0], dtype=tf.int32)), training=False)
    trunk, tail = make_trunk_and_tail(tf, backbone)

    store = cache_maps(tf, trunk, train_r + val_r + test_r, config, cache_dir / f"keras_trunk_{config.image_size}.npz")

    if check:
        recs = test_r[:4]
        images = np.stack([K._load_image(r, config.image_size, tf.keras.applications.resnet50.preprocess_input) for r in recs])
        full = backbone(images, training=False).numpy()
        cached = tail(tf.constant(np.stack([store[r.image_path] for r in recs]))).numpy()
        print(f"Cached path vs full backbone: max |feature difference| = {np.abs(full - cached).max():.2e} "
              f"(feature scale {np.abs(full).max():.2e})")

    extra = None
    if variant == "image_only":
        extra = {"hidden": tf.keras.layers.Dense(config.hidden_dim, activation="relu", name="image_only_hidden"),
                 "out": tf.keras.layers.Dense(3, name="image_only_logits")}
        extra["out"](extra["hidden"](tf.zeros((1, 2048))))
    backbone_vars = list(backbone.trainable_variables)
    ids = {id(v) for v in backbone_vars}
    if variant == "image_only":
        head_vars = extra["hidden"].trainable_variables + extra["out"].trainable_variables
    elif variant == "no_gate":
        head_vars = model.hidden.trainable_variables + model.output_layer.trainable_variables
    else:
        head_vars = [v for v in model.trainable_variables if id(v) not in ids]
    print(f"Variant: {variant}")
    print(f"Trainable: conv5_block3 {sum(int(np.prod(v.shape)) for v in backbone_vars):,}, "
          f"head {sum(int(np.prod(v.shape)) for v in head_vars):,}")
    opt_b = tf.keras.optimizers.Adam(config.backbone_learning_rate)
    opt_h = tf.keras.optimizers.Adam(config.head_learning_rate)
    loss_none = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")
    loss_sum = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="sum")
    cw = tf.constant(config.class_weights, dtype=tf.float32) if config.class_weights else None

    def pack_arrays(groups):
        recs = [r for g in groups for r in g]
        gi = np.asarray([k for k, g in enumerate(groups) for _ in g], dtype=np.int32)
        maps = np.stack([store[r.image_path] for r in recs])
        labels = np.asarray([r.label_index for r in recs], dtype=np.int64)
        return maps, gi, labels, recs

    def feature_table(records):
        """Current pooled features (no gradient) for random-context sampling."""
        out = {}
        for start in range(0, len(records), 64):
            chunk = records[start:start + 64]
            feats = tail(tf.constant(np.stack([store[r.image_path] for r in chunk]))).numpy()
            out.update({r.image_id: f for r, f in zip(chunk, feats)})
        return out

    def random_contexts(recs, pool_records, table, rng_):
        by_group = {}
        for r in pool_records:
            by_group.setdefault(r.group_id, []).append(r.image_id)
        ctx = []
        for r in recs:
            k = len(by_group.get(r.group_id, [])) - 1
            candidates = [p.image_id for p in pool_records if p.group_id != r.group_id]
            if k <= 0 or not candidates:
                ctx.append(np.zeros(2048, dtype=np.float32))
                continue
            picks = rng_.sample(candidates, min(k, len(candidates)))
            ctx.append(np.mean([table[i] for i in picks], axis=0).astype(np.float32))
        return tf.constant(np.stack(ctx))

    def evaluate(records):
        packs = K._make_group_packs(records, config.batch_size, shuffle=False, rng=random.Random(config.seed))
        labels_all, probs_all, rows, total = [], [], [], 0.0
        table = feature_table(records) if variant == "random_context" else None
        eval_rng = random.Random(config.seed + 2)
        for groups in packs:
            maps, gi, labels, recs = pack_arrays(groups)
            rc = random_contexts(recs, records, table, eval_rng) if table is not None else None
            logits = head_logits(tf, model, tail(tf.constant(maps)), gi, training=False,
                                 variant=variant, extra=extra, random_ctx=rc)
            total += float(loss_sum(labels, logits).numpy())
            probs = tf.nn.softmax(logits, axis=1).numpy()
            labels_all.append(labels)
            probs_all.append(probs)
            rows += [prediction_row(r.image_path, t, int(np.argmax(p))) for r, t, p in zip(recs, labels, probs)]
        labels_all, probs_all = np.concatenate(labels_all), np.concatenate(probs_all)
        metrics = K._metrics(labels_all, probs_all)
        metrics["loss"] = total / len(labels_all)
        metrics["images"] = int(len(labels_all))
        return metrics, rows, probs_all

    all_weights = list(model.weights) + ([w for layer in extra.values() for w in layer.weights] if extra else [])
    history, best, stale, lr_stale, best_weights = [], float("inf"), 0, 0, None
    rng = random.Random(config.seed)
    ctx_rng = random.Random(config.seed + 1)
    for epoch in range(1, config.epochs + 1):
        start = time.perf_counter()
        tr_sum, tr_n = 0.0, 0
        train_table = feature_table(train_r) if variant == "random_context" else None
        for groups in K._make_group_packs(train_r, config.batch_size, shuffle=True, rng=rng):
            maps, gi, labels, recs = pack_arrays(groups)
            rc = random_contexts(recs, train_r, train_table, ctx_rng) if train_table is not None else None
            with tf.GradientTape() as tape:
                logits = head_logits(tf, model, tail(tf.constant(maps)), gi, training=True,
                                     variant=variant, extra=extra, random_ctx=rc)
                per = loss_none(labels, logits)
                if cw is not None:
                    per = per * tf.gather(cw, labels)
                loss = tf.reduce_mean(per)
            grads = tape.gradient(loss, backbone_vars + head_vars)
            k = len(backbone_vars)
            opt_b.apply_gradients([(g, v) for g, v in zip(grads[:k], backbone_vars) if g is not None])
            opt_h.apply_gradients([(g, v) for g, v in zip(grads[k:], head_vars) if g is not None])
            tr_sum += float(tf.reduce_sum(per).numpy())
            tr_n += len(labels)
        vm, vrows, _ = evaluate(val_r)
        row = {"epoch": epoch, "train_loss": tr_sum / tr_n, "val_loss": vm["loss"], "val_accuracy": vm["accuracy"],
               "val_macro_f1": vm["macro_f1"], "val_macro_roc_auc_ovr": vm["macro_roc_auc_ovr"],
               "backbone_learning_rate": float(opt_b.learning_rate.numpy()),
               "head_learning_rate": float(opt_h.learning_rate.numpy()), "seconds": time.perf_counter() - start}
        history.append(row)
        print(f"epoch {epoch:2d} train {row['train_loss']:.4f} val {vm['loss']:.4f} acc {vm['accuracy']:.4f} "
              f"mF1 {vm['macro_f1']:.4f} lr {row['backbone_learning_rate']:.0e}/{row['head_learning_rate']:.0e} "
              f"{row['seconds']:.0f}s", flush=True)
        if vm["loss"] < best:
            best, stale, lr_stale = vm["loss"], 0, 0
            best_weights = [v.numpy().copy() for v in all_weights]
            K._write_json(out_dir / "best_validation_metrics.json", vm)
        else:
            stale += 1
            lr_stale += 1
            if lr_stale >= config.reduce_lr_patience:
                for opt in (opt_b, opt_h):
                    opt.learning_rate.assign(max(float(opt.learning_rate.numpy()) * 0.2, 1e-7))
                lr_stale = 0
        if stale >= config.patience:
            break
    for v, w in zip(all_weights, best_weights):
        v.assign(w)
    # Best weights, for external evaluation (evaluate_external.py). The model file has the same
    # layout as best.weights.h5 of train_keras.py. image_only adds its own head as .npz.
    model.save_weights(str(out_dir / "best.weights.h5"))
    if extra:
        np.savez(out_dir / "image_only_head.npz", **{w.path.replace("/", "__"): w.numpy()
                                                      for layer in extra.values() for w in layer.weights})
    tm, trows, probs = evaluate(test_r)
    K._write_json(out_dir / "test_metrics.json", tm)
    K._write_csv(out_dir / "test_predictions.csv", trows)
    K._write_json(out_dir / "history.json", history)
    summary = {"status": "complete", "variant": variant, "epochs_completed": len(history),
               "best_epoch": int(min(history, key=lambda h: h["val_loss"])["epoch"]), "best_val_loss": best,
               "test_metrics": tm}
    K._write_json(out_dir / "training_summary.json", summary)
    print(f"Best epoch {summary['best_epoch']}. Test: accuracy {tm['accuracy']:.4f} macro-F1 {tm['macro_f1']:.4f} "
          f"balanced {tm['balanced_accuracy']:.4f} ROC-AUC {tm['macro_roc_auc_ovr']:.4f}")
    print(f"Wrote {out_dir}")


def main(argv=None):
    parser = K._parser()
    parser.description = __doc__.splitlines()[0]
    parser.add_argument("--cache-dir", type=Path, default=Path("features/keras_resnet50_trunk"))
    parser.add_argument("--check-equivalence", action="store_true")
    parser.add_argument("--variant", choices=["full", "image_only", "no_gate", "random_context"], default="full",
                        help="Ablation variant (see module docstring).")
    parser.add_argument("--split1-class-weights", action="store_true",
                        help="Use the balanced class weights of split 1.")
    args = parser.parse_args(argv)
    cache_dir, check, split1_cw, variant = args.cache_dir, args.check_equivalence, args.split1_class_weights, args.variant
    for key in ("cache_dir", "check_equivalence", "split1_class_weights", "variant"):
        delattr(args, key)
    if split1_cw:
        args.class_weights = SPLIT1_BALANCED_CLASS_WEIGHTS
    elif args.class_weights is not None:
        args.class_weights = tuple(args.class_weights)
    run(K.KerasGatedConfig(**vars(args)), cache_dir, check, variant)


if __name__ == "__main__":
    main()
