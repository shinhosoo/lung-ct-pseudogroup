r"""Train the ResNet50 classifier with gated leave-one-out pseudo-group context (keras_gated_training.main).

Requires tensorflow, scikit-learn, Pillow and the Keras ImageNet ResNet50 weights
(resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5). --split1-class-weights uses the balanced class weights
of split 1 (3.0935 / 0.6455 / 0.8869).

    python src/classification_keras/train_keras.py --train-csv SPLIT/train.csv --val-csv SPLIT/val.csv \
        --test-csv SPLIT/test.csv --dataset-root "data/The IQ-OTHNCCD lung cancer dataset" \
        --imagenet-weights resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5 --output-dir outputs/keras/split1
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from classification_keras.keras_gated_training import main  # noqa: E402

# Balanced class weights of split 1.
SPLIT1_BALANCED_CLASS_WEIGHTS = ("3.0934959349593494", "0.645462256149279", "0.8869463869463869")

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--split1-class-weights" in argv:
        argv = [a for a in argv if a != "--split1-class-weights"]
        argv = ["--class-weights", *SPLIT1_BALANCED_CLASS_WEIGHTS, *argv]
    main(argv)
