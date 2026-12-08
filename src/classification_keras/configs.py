"""Class names and label indices (Bengin cases 0, Malignant cases 1, Normal cases 2), as in the split CSVs.
"""

from __future__ import annotations

CLASS_ORDER = ("Benign", "Malignant", "Normal")
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASS_ORDER)}
NUM_CLASSES = len(CLASS_ORDER)
