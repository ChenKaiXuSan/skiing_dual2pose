"""Refuse Ski-PTZ-Pose detector outputs that are named by position instead of by frame id.

The monocular estimator stored the outputs for a camera under zero-based positions
(``000000_sam3d_body.npz`` for the first image), whereas the dataset identifies images and
labels by frame ids that start between 12 and 22. Every reader looks detector files up by frame
id, so on the original dataset root each label was paired with the estimate of an image 12-22
frames later. ``dual2pose.experiments.revision.build_ski_aligned_root`` builds a root in which
the detector files are named by frame id; set DUAL2POSE_SKI_ROOT to it.

A directory is taken to be named by position when its first detector file has a lower number
than the first image id of the same camera. Setting DUAL2POSE_SKI_LEGACY_POSITION_PAIRING=1
accepts such directories with a warning, only to reproduce the results obtained before the fix.
This module has no third-party imports (it is also used in the TensorFlow environment).
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import warnings

LEGACY_ENV = "DUAL2POSE_SKI_LEGACY_POSITION_PAIRING"
_DETECTOR_PART = "sam3d_body_results/inference"


@lru_cache(maxsize=None)
def _check(detector_dir: str, frames_dir: str, legacy: bool) -> None:
    detector_ids = [int(p.name.split("_", 1)[0]) for p in Path(detector_dir).glob("*_sam3d_body.npz")]
    image_ids = [int(p.stem.rsplit("_", 1)[-1]) for p in Path(frames_dir).glob("image_*.png")]
    if not detector_ids or not image_ids or min(detector_ids) >= min(image_ids):
        return
    message = (f"Ski-PTZ-Pose detector outputs in {detector_dir} are named by position (first file "
               f"{min(detector_ids):06d}, first image id {min(image_ids)}); reading them by frame id pairs every "
               "label with a later image. Use the root built by dual2pose.experiments.revision.build_ski_aligned_root, "
               f"or set {LEGACY_ENV}=1 to reproduce the results obtained before the frame-pairing fix.")
    if not legacy:
        raise RuntimeError(message)
    warnings.warn(message, stacklevel=3)


def require_frame_id_naming(detector_dir, frames_dir=None) -> None:
    """Raise unless the detector files in ``detector_dir`` are named by dataset frame id.

    ``frames_dir`` holds the ``image_<frame id>.png`` files of the same camera; by default it is
    derived from the dataset layout (``sam3d_body_results/inference`` replaced by ``data``).
    Directories without detector files or without images are not judged.
    """
    detector_dir = str(detector_dir)
    if frames_dir is None:
        frames_dir = detector_dir.replace(_DETECTOR_PART, "data")
    _check(detector_dir, str(frames_dir), os.environ.get(LEGACY_ENV) == "1")
