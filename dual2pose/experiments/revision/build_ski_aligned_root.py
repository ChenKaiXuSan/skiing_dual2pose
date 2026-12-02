"""Build a Ski-PTZ-Pose dataset view in which detector outputs are named by dataset frame id.

Problem this fixes. The monocular estimator was run over the images of each camera in
sorted order and saved ``<position:06d>_sam3d_body.npz`` with a 0-based position (and the
same positions in ``none_detected_frames.txt``). The dataset's images and labels use the
dataset frame id, which starts at 12-22 depending on the sequence. The Ski loaders look up
detector files by dataset frame id, so the pose paired with label frame f was in fact the
estimate for image f + (first frame id): both input streams were 12-22 frames ahead of the
reference in every Ski experiment. Unity is unaffected (its frame ids start at 0).

Fix. This script creates ``<output>`` with
    data, index_mapping, pseudo_gt_exports   symlinks to the original dataset
    sam3d_body_results/inference/<split>/seq_<s>/cam_<c>/<frame_id:06d>_sam3d_body.npz
                                             symlinks to the original position-named files
    .../none_detected_frames.txt             the same list translated to frame ids
Setting DUAL2POSE_SKI_ROOT to ``<output>`` makes every existing loader read correctly
paired detector outputs; no original file is modified. The root is built as
``<output>.partial`` and renamed to ``<output>`` only after the check below has passed; after
a failed check the partial root keeps an alignment_report.json with the reason.

The mapping position -> frame id is the sorted list of image ids of that camera. It is
checked against the 2D annotations: the mean distance between detected and annotated 2D
joints must be smallest at zero shift after re-pairing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from dual2pose.map_config import (
    FILTERED_15_TO_COMMON_13_INDICES, H36M_17_TO_COMMON_13_INDICES, filter_sam3d_body_kpts)


def image_ids(frames_dir: Path) -> list[int]:
    return sorted(int(p.stem.split("_")[-1]) for p in frames_dir.glob("image_*.png"))


def build(source: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    for name in ("data", "index_mapping", "pseudo_gt_exports"):
        (output / name).symlink_to((source / name).resolve(), target_is_directory=True)
    report = {"source": str(source), "sequences": {}}
    for split in ("train", "test"):
        for seq_dir in sorted((source / "data" / split).glob("seq_*")):
            for cam_dir in sorted(seq_dir.glob("cam_*")):
                relative = Path("sam3d_body_results/inference") / split / seq_dir.name / cam_dir.name
                detector = source / relative
                if not detector.is_dir():
                    continue
                ids = image_ids(cam_dir)
                target = output / relative
                target.mkdir(parents=True)
                linked = 0
                for path in sorted(detector.glob("*_sam3d_body.npz")):
                    position = int(path.name.split("_", 1)[0])
                    if position >= len(ids):
                        raise RuntimeError(f"Detector position {position} exceeds {len(ids)} images: {detector}")
                    (target / f"{ids[position]:06d}_sam3d_body.npz").symlink_to(path.resolve())
                    linked += 1
                none_file = detector / "none_detected_frames.txt"
                missing = []
                if none_file.exists():
                    missing = [ids[int(line)] for line in none_file.read_text().split() if line.strip()]
                    (target / "none_detected_frames.txt").write_text("\n".join(str(i) for i in missing) + "\n")
                report["sequences"][f"{split}/{seq_dir.name}/{cam_dir.name}"] = {
                    "images": len(ids), "first_frame_id": ids[0] if ids else None,
                    "detector_files": linked, "none_detected": len(missing)}
    return report


def check(root: Path, shifts=(-2, -1, 0, 1, 2)) -> dict:
    """Mean detected-vs-annotated 2D distance (px, 256-px images) at small frame shifts."""
    result = {}
    for split in ("train", "test"):
        with h5py.File(root / "data" / split / "labels.h5", "r") as handle:
            seq = handle["seq"][:].astype(int).ravel()
            cam = handle["cam"][:].astype(int).ravel()
            frame = handle["frame"][:].astype(int).ravel()
            label = handle["2D"][:].reshape(-1, 17, 2)[:, H36M_17_TO_COMMON_13_INDICES] * 256.0
        rows = {(s, c, f): i for i, (s, c, f) in enumerate(zip(seq, cam, frame))}
        for s in sorted(set(seq)):
            errors = {k: [] for k in shifts}
            for c in sorted(set(cam[seq == s])):
                directory = root / "sam3d_body_results/inference" / split / f"seq_{s}" / f"cam_{c:02d}"
                for path in directory.glob("*_sam3d_body.npz"):
                    f = int(path.name.split("_", 1)[0])
                    pose = np.load(path, allow_pickle=True)["output"].item()["pred_keypoints_2d"]
                    pose = filter_sam3d_body_kpts(pose)[FILTERED_15_TO_COMMON_13_INDICES]
                    for k in shifts:
                        if (s, c, f + k) in rows:
                            errors[k].append(np.linalg.norm(pose - label[rows[(s, c, f + k)]], axis=-1).mean())
            means = {k: float(np.mean(v)) for k, v in errors.items() if v}
            best = min(means, key=means.get)
            result[f"{split}/seq_{s}"] = {"best_shift": best, "px_at_zero_shift": means[0], "px_by_shift": means}
            if best != 0:
                raise RuntimeError(f"Re-pairing check failed for {split}/seq_{s}: best shift {best}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="original Ski-PosePTZ dataset root")
    parser.add_argument("--output", type=Path, required=True, help="new aligned root (must not exist)")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    # Build and check under a temporary name; only a root that passed the check gets the final name.
    partial = args.output.with_name(args.output.name + ".partial")
    report = build(args.source.resolve(), partial)
    try:
        report["check_2d"] = check(partial)
    except RuntimeError as error:
        report["check_2d_failed"] = str(error)
        (partial / "alignment_report.json").write_text(json.dumps(report, indent=2) + "\n")
        raise
    (partial / "alignment_report.json").write_text(json.dumps(report, indent=2) + "\n")
    partial.rename(args.output)
    for name, value in report["check_2d"].items():
        print(f"{name}: best shift {value['best_shift']}, {value['px_at_zero_shift']:.1f} px at zero shift")
