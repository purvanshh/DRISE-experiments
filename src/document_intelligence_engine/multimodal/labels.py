"""Project BIO label scheme consumed by postprocessing.entity_grouping.

Kept dependency-free so inference code can import it without pulling in
training-only packages (``datasets``, ``seqeval``).
"""

LABEL_LIST = ["O", "B-KEY", "I-KEY", "B-VALUE", "I-VALUE"]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}
NUM_LABELS = len(LABEL_LIST)
