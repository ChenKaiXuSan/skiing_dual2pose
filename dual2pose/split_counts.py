"""Sample counts of the fixed splits, shared by every consumer of the pose caches.

This module has no third-party imports, so that the TensorFlow environment of the MetaPose
adapter, which has no PyTorch, can use it as well.
"""

EXPECTED = {"unity": {"train": 193320, "val": 128880, "test": 64440},
            "ski": {"train": 150, "test": 30}}

# Ski-PTZ-Pose training caches exported before detector outputs were paired with the labels by
# dataset frame id hold 145 entries (five camera pairs then had too few common frames). They
# remain readable so that the earlier results can be reproduced.
LEGACY_COUNTS = {("ski", "train"): 145}


def accepted_counts(dataset, split):
    """Sample counts accepted for a cache split: the current one and, for Ski training, the earlier one."""
    counts = (EXPECTED[dataset][split],)
    legacy = LEGACY_COUNTS.get((dataset, split))
    return counts + ((legacy,) if legacy is not None else ())
