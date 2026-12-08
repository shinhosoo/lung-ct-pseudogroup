"""ImageNet-pretrained CNN baselines.

Settings: input 224 x 224, Adam, learning rate 1e-4, batch size 16, dropout 0.1, at most 30 epochs, early stopping
on the validation loss (patience 8) with the best epoch restored, cross-entropy without class weighting. Metrics
Accuracy, Macro-F1 and Weighted-F1.

Options (written to run_config.json):
  --head          "mlp" (default): Dense(256, relu) -> Dropout -> Dense(3). "linear": Dropout -> Dense(3)
  --trainable     "all" (default, whole network fine-tuned) or "head" (backbone frozen)
  --seed          random seed (default 0)
The backbone is called with training=False (BatchNorm statistics frozen) and uses the preprocess_input function
of its keras.applications module.

Models: VGG16, DenseNet201, Xception, InceptionResNetV2, EfficientNetB0, ResNet50.
Weights: --weights imagenet downloads the Keras ImageNet weights. A local .h5 path also works.

Example (run from the repository root):

    python src/classification_keras/train_baseline_cnn.py --model ResNet50         --split-dir grouping_and_splits/splits_released/split1         --image-root "/path/to/The IQ-OTHNCCD lung cancer dataset"         --output-dir outputs/baselines/iq_group/ResNet50
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from classification_keras.metrics import prediction_row  # noqa: E402
from classification_keras.schema import audit_splits, read_split_csv  # noqa: E402

CLASSES = ("Benign", "Malignant", "Normal")
MODELS = {  # name -> (keras.applications constructor, preprocess module)
    "VGG16": ("VGG16", "vgg16"),
    "DenseNet201": ("DenseNet201", "densenet"),
    "Xception": ("Xception", "xception"),
    "InceptionResNetV2": ("InceptionResNetV2", "inception_resnet_v2"),
    "EfficientNetB0": ("EfficientNetB0", "efficientnet"),
    "ResNet50": ("ResNet50", "resnet50"),
}


def load_images(records, size):
    # same resizing as keras_gated_training._load_image (PIL default resample)
    return np.stack([np.asarray(Image.open(r.image_path).convert("RGB").resize((size, size)), dtype=np.uint8)
                     for r in records])


def metrics(y, prob):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
    p = prob.argmax(1)
    labels = [0, 1, 2]
    return {"accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, p, labels=labels, average="weighted", zero_division=0)),
            "macro_precision": float(precision_score(y, p, labels=labels, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y, p, labels=labels, average="macro", zero_division=0)),
            "class_order": list(CLASSES), "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist(),
            "images": int(len(y))}


def build(tf, name, weights, size, head, trainable, dropout, hidden):
    ctor, prep = MODELS[name]
    base = getattr(tf.keras.applications, ctor)(include_top=False, weights=weights, pooling="avg",
                                                 input_shape=(size, size, 3))
    base.trainable = trainable == "all"
    preprocess = getattr(tf.keras.applications, prep).preprocess_input
    inp = tf.keras.Input((size, size, 3), dtype="float32")
    x = base(preprocess(inp), training=False)  # BatchNorm statistics frozen
    if head == "mlp":
        x = tf.keras.layers.Dense(hidden, activation="relu", name="hidden")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    out = tf.keras.layers.Dense(len(CLASSES), name="logits")(x)
    return tf.keras.Model(inp, out, name=f"baseline_{name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--split-dir", required=True, type=Path, help="Folder with train.csv, val.csv, test.csv.")
    ap.add_argument("--image-root", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--weights", default="imagenet", help="'imagenet', a local .h5 file, or 'none' (random, for tests).")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--head", choices=["mlp", "linear"], default="mlp")
    ap.add_argument("--trainable", choices=["all", "head"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    random.seed(args.seed)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    recs = {p: read_split_csv(args.split_dir / f"{p}.csv", args.image_root, True) for p in ("train", "val", "test")}
    audit = None
    try:
        audit = audit_splits(recs)
    except ValueError as e:  # image-level splits share pseudo-groups on purpose
        audit = {"group_disjoint": False, "note": str(e)}
    data = {p: (load_images(r, args.image_size).astype(np.float32), np.array([x.label_index for x in r]))
            for p, r in recs.items()}

    model = build(tf, args.model, None if args.weights == "none" else args.weights, args.image_size, args.head, args.trainable, args.dropout, args.hidden)
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    start = time.time()
    hist = model.fit(data["train"][0], data["train"][1], validation_data=data["val"], epochs=args.epochs,
                     batch_size=args.batch_size, shuffle=True, verbose=2,
                     callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                                                 restore_best_weights=True)])
    prob = tf.nn.softmax(model.predict(data["test"][0], batch_size=32, verbose=0), axis=1).numpy()
    m = metrics(data["test"][1], prob)
    rows = []
    for r, t, pr in zip(recs["test"], data["test"][1], prob):
        row = prediction_row(r.image_path, int(t), int(np.argmax(pr)))
        row.update({"relative_path": r.relative_path, **{f"prob_{c}": f"{v:.6f}" for c, v in zip(CLASSES, pr)}})
        rows.append(row)
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    val_losses = hist.history["val_loss"]
    (out / "test_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(hist.history, indent=2), encoding="utf-8")
    (out / "run_config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()},
                                                     "best_epoch": int(np.argmin(val_losses)) + 1,
                                                     "epochs_run": len(val_losses), "split_audit": audit,
                                                     "seconds": round(time.time() - start, 1),
                                                     "tensorflow": tf.__version__}, indent=2), encoding="utf-8")
    model.save(out / "best_model.keras")
    print(f"{args.model}: accuracy {m['accuracy']:.4f} macro-F1 {m['macro_f1']:.4f} weighted-F1 {m['weighted_f1']:.4f}")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
