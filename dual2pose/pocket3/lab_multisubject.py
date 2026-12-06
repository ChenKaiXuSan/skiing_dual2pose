#!/usr/bin/env python3
"""Five-participant laboratory recording of 2026-12-04 (package ``skiing_lab_20261204``).

Five participants (P01-P05) each perform two motions (``01_stepping``, ``02_ski_arm_swing``)
while two operators film them with hand-held DJI Osmo Pocket 3 cameras (portrait,
59.94 frames per second).  Ten calibrated Sony RX0 cameras record the same interval; their
Sapiens2 detections are triangulated into a metric pseudo-reference (``gt_mhr70.npz``,
MHR70 joint order, metres, CAM1 frame).  Neither Pocket camera is calibrated and no camera
parameter enters any method; SAM 3D Body was run on each Pocket stream with its default
field of view.

Protocol (mirrors the laboratory protocol of the manuscript, Section IV-G):

* ``pocket3_1`` is the left stream and ``pocket3_2`` the right stream.  The package's
  synchronization table (sync v5) gives, for every CAM1 frame, the nearest frame of each
  Pocket and its residual time; the true CAM1-time of that Pocket frame is
  ``reference_pts + residual``.  Every left frame is paired with the right frame nearest
  in true time (residual at most half a 59.94-fps frame), and the reference is linearly
  interpolated to the true time of the left frame.  sync v5 was refined by reprojecting the
  RX0 reference into the Pocket images, which a deployment cannot do; ``pairing="v3"``
  pairs the two Pocket streams with the coarse v3 offsets instead (RX0 timecode and the
  QR-code clock filmed by both Pockets), while the reference is still interpolated to the
  v5 time of the left frame.
* The streams are subsampled to 29.97 frames per second (every second CAM1 row, ``phase``
  0 or 1), so that a 30-frame window spans 1 s as in the earlier laboratory recording.
* Model joints are the 15 joints of ``FILTERED_KPTS_MAPPING``; both SAM 3D Body and the
  reference use MHR70, so the same 15 indices are read from both (no joint-name mapping).
  ``neck="mhr"`` (primary) keeps the reference neck; ``neck="shoulder_midpoint"`` replaces
  it by the shoulder midpoint, the convention of the earlier recording ``chen_4``.
* A frame is usable when both Pocket predictions exist, neither person box touches the
  image border, both pairings are within half a source frame, and the reference has
  reliable eyes, shoulders, hips and neck at that time.  Windows are runs of 30 usable
  frames (``evaluate.build_windows``).  A reference joint is reliable when it is valid at
  both interpolation nodes; ``filled`` marks points the reference optimisation filled in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from dual2pose.map_config import SAM3D_BODY_MAPPING

DEFAULT_ROOT = Path(os.environ.get(
    "DUAL2POSE_LAB1204_ROOT",
    str(Path(os.environ.get("DUAL2POSE_DATA_ROOT", "/nonexistent")) / "skiing_lab_20261204")))
SYNC_DIR = "synchronization/sync_20261205_joint_v5"
GT_DIR = "derived/gt_final_v20opt_20261205"
SAM_DIR = "derived/sam3d_body"
MHR70_TO_MODEL15: List[int] = list(SAM3D_BODY_MAPPING)          # [1, 2, 5, ..., 41, 62, 69]
SUBJECTS: Tuple[str, ...] = ("P01", "P02", "P03", "P04", "P05")
ACTIONS: Tuple[str, ...] = ("01_stepping", "02_ski_arm_swing")
TAKES: Dict[Tuple[str, str], str] = {(s, a): "take01" for s in SUBJECTS for a in ACTIONS}
TAKES[("P01", "02_ski_arm_swing")] = "take02"                    # take01 was excluded by the package
SOURCE_FRAME_S = 1001.0 / 60000.0                                # one CAM1 / Pocket frame at 59.94 fps
STEP = 2                                                         # 59.94 -> 29.97 fps
# model-15 indices: eyes 0/1, shoulders 2/3, hips 6/7, neck 14
EYES, SHOULDERS, HIPS, NECK = (0, 1), (2, 3), (6, 7), 14
ANCHORS = [*EYES, *SHOULDERS, *HIPS, NECK]
NECK_CONVENTIONS = ("mhr", "shoulder_midpoint")
PAIRINGS = ("v5", "v3")


def trial_name(subject: str, action: str) -> str:
    return f"{subject}__{action}__{TAKES[(subject, action)]}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Trial:
    """One take at 29.97 fps: raw model-15 streams, reference and per-frame flags."""
    name: str
    subject: str
    action: str
    left: np.ndarray            # (N,15,3) SAM 3D Body, pocket3_1, metres, model body frame
    right: np.ndarray           # (N,15,3) pocket3_2, paired by true time
    target: np.ndarray          # (N,15,3) reference at the true time of the left frame (0 where unreliable)
    reliable: np.ndarray        # (N,15)
    filled: np.ndarray          # (N,15)
    usable: np.ndarray          # (N,)
    time_s: np.ndarray          # (N,) true CAM1 time of the left frame
    pair_residual_s: np.ndarray  # (N,) right minus left true time
    rows: np.ndarray            # (N,) CAM1 row of the left frame
    sources: Dict[str, str] = field(default_factory=dict)

    def windows(self, window: int = 30, stride: int = 30) -> List[int]:
        from dual2pose.pocket3.evaluate import build_windows
        return build_windows(self.usable, window, stride)

    def gather(self, starts: List[int], window: int = 30):
        """(W,T,15,3) left, right, target and (W,T,15) reliable, filled for the given starts."""
        if not starts:
            raise ValueError(f"{self.name}: no windows")
        idx = np.stack([np.arange(s, s + window) for s in starts])
        return (self.left[idx], self.right[idx], self.target[idx], self.reliable[idx], self.filled[idx])


def _load_pocket(root: Path, subject: str, action: str, take: str, k: int):
    path = root / SAM_DIR / subject / action / take / f"pocket3_{k}" / "prediction_mhr70.npz"
    z = np.load(path, allow_pickle=False)
    r2f = np.asarray(z["row_to_frame_index"])
    idx = np.clip(r2f, 0, None)
    pose = np.asarray(z["raw_keypoints_m"], dtype=np.float64)[idx][:, MHR70_TO_MODEL15]
    ok = (r2f >= 0) & np.asarray(z["valid"])[idx] & ~np.asarray(z["box_touches_border"])[idx]
    ok &= np.isfinite(pose).all(axis=(1, 2))
    return pose, ok, path


def _pair_nearest(t_left: np.ndarray, t_right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Index of the right row nearest in true time to every left row, and the signed residual."""
    if np.any(np.diff(t_right) <= 0):
        raise ValueError("Right-stream true times must increase")
    pos = np.searchsorted(t_right, t_left)
    cand = np.stack([np.clip(pos - 1, 0, len(t_right) - 1), np.clip(pos, 0, len(t_right) - 1)], axis=1)
    diff = t_right[cand] - t_left[:, None]
    best = np.argmin(np.abs(diff), axis=1)
    rows = np.arange(len(t_left))
    return cand[rows, best], diff[rows, best]


def _interpolate(t_query: np.ndarray, t_nodes: np.ndarray, points: np.ndarray, valid: np.ndarray,
                 filled: np.ndarray):
    """Linear interpolation of (F,J,3) reference points at t_query; reliable only between two valid nodes."""
    if np.any(np.diff(t_nodes) <= 0):
        raise ValueError("Reference times must increase")
    hi = np.searchsorted(t_nodes, t_query, side="right")
    inside = (hi > 0) & (hi < len(t_nodes))
    hi = np.clip(hi, 1, len(t_nodes) - 1)
    lo = hi - 1
    w = ((t_query - t_nodes[lo]) / (t_nodes[hi] - t_nodes[lo]))[:, None, None]
    p_lo = np.nan_to_num(points[lo]); p_hi = np.nan_to_num(points[hi])
    out = (1.0 - w) * p_lo + w * p_hi
    rel = valid[lo] & valid[hi] & inside[:, None]
    rel &= np.isfinite(points[lo]).all(-1) & np.isfinite(points[hi]).all(-1)
    fil = (filled[lo] | filled[hi]) & rel
    return np.where(rel[..., None], out, 0.0), rel, fil


def load_trial(root: Path, subject: str, action: str, *, phase: int = 0, neck: str = "mhr",
               pairing: str = "v5") -> Trial:
    if phase not in (0, 1):
        raise ValueError("phase must be 0 or 1")
    if pairing not in PAIRINGS:
        raise ValueError(f"pairing must be one of {PAIRINGS}")
    if neck not in NECK_CONVENTIONS:
        raise ValueError(f"neck must be one of {NECK_CONVENTIONS}")
    root = Path(root)
    take = TAKES[(subject, action)]
    name = trial_name(subject, action)
    sync_path = root / SYNC_DIR / "trials" / name / "frame_mapping.npz"
    gt_path = root / GT_DIR / subject / action / take / "gt_rx0_10cam" / "gt_mhr70.npz"
    m = np.load(sync_path)
    g = np.load(gt_path, allow_pickle=False)
    ref_pts = np.asarray(m["reference_pts"], dtype=np.float64)
    if not np.array_equal(np.diff(np.asarray(m["reference_frame"])), np.ones(len(ref_pts) - 1, dtype=int)):
        raise ValueError(f"{name}: CAM1 rows are not consecutive frames")
    if not np.allclose(np.asarray(g["reference_pts"], dtype=np.float64), ref_pts, rtol=0, atol=1e-9):
        raise ValueError(f"{name}: reference rows differ from the synchronization rows")

    left_all, left_ok, left_path = _load_pocket(root, subject, action, take, 1)
    right_all, right_ok, right_path = _load_pocket(root, subject, action, take, 2)
    t_left = ref_pts + np.asarray(m["pocket3_1_residual_seconds"], dtype=np.float64)
    t_right = ref_pts + np.asarray(m["pocket3_2_residual_seconds"], dtype=np.float64)
    if np.any(np.abs(t_left - ref_pts) > 0.5 * SOURCE_FRAME_S + 1e-6) or \
            np.any(np.abs(t_right - ref_pts) > 0.5 * SOURCE_FRAME_S + 1e-6):
        raise ValueError(f"{name}: synchronization residual above half a frame")
    if pairing == "v5":
        j, resid = _pair_nearest(t_left, t_right)
    else:
        # source_pts = CAM1_pts + offset, so a frame believed at CAM1 time t under v3 is truly at
        # t + (v3 - v5) offset difference; pair by the times a deployment would believe.
        devices = json.loads((root / SYNC_DIR / "trials" / name / "manifest.json").read_text())["devices"]
        shift = {k: devices[f"pocket3_{k}"]["offset_seconds"] - devices[f"pocket3_{k}"]["v3_offset_seconds"]
                 for k in (1, 2)}
        j, _ = _pair_nearest(t_left + shift[1], t_right + shift[2])
        resid = t_right[j] - t_left

    pts = np.asarray(g["points_world_m"], dtype=np.float64)[:, MHR70_TO_MODEL15]
    val = np.asarray(g["valid"])[:, MHR70_TO_MODEL15]
    fil = np.asarray(g["filled"])[:, MHR70_TO_MODEL15]
    target, rel, filled = _interpolate(t_left, ref_pts, pts, val, fil)
    if neck == "shoulder_midpoint":
        target[:, NECK] = target[:, list(SHOULDERS)].mean(axis=1)
        rel[:, NECK] = rel[:, SHOULDERS[0]] & rel[:, SHOULDERS[1]]
        filled[:, NECK] = filled[:, SHOULDERS[0]] | filled[:, SHOULDERS[1]]
        target[~rel[:, NECK], NECK] = 0.0

    right = right_all[j]
    max_pair = (0.5 if pairing == "v5" else 2.0) * SOURCE_FRAME_S + 1e-6
    usable = left_ok & right_ok[j] & (np.abs(resid) <= max_pair) & rel[:, ANCHORS].all(axis=1)
    keep = np.arange(phase, len(ref_pts), STEP)
    sources = {str(p.relative_to(root)): sha256(p) for p in (sync_path, gt_path, left_path, right_path)}
    return Trial(name=name, subject=subject, action=action,
                 left=left_all[keep].astype(np.float32), right=right[keep].astype(np.float32),
                 target=target[keep].astype(np.float32), reliable=rel[keep], filled=filled[keep],
                 usable=usable[keep], time_s=t_left[keep], pair_residual_s=resid[keep], rows=keep,
                 sources=sources)


def load_all(root: Path = DEFAULT_ROOT, *, phase: int = 0, neck: str = "mhr", pairing: str = "v5") -> Dict[str, Trial]:
    return {trial_name(s, a): load_trial(root, s, a, phase=phase, neck=neck, pairing=pairing)
            for s in SUBJECTS for a in ACTIONS}


def describe(root: Path = DEFAULT_ROOT, window: int = 30) -> dict:
    """Counts used in the manuscript: usable frames and windows per take, pairing residuals."""
    out = {"root": str(root), "fps": 60000 / 1001 / STEP, "window": window, "takes": {}}
    for name, tr in load_all(root).items():
        test = tr.windows(window, window)
        train = tr.windows(window, 5)
        out["takes"][name] = {
            "frames_29_97fps": int(len(tr.usable)), "usable_frames": int(tr.usable.sum()),
            "test_windows": len(test), "train_windows_stride5": len(train),
            "max_abs_pair_residual_ms": float(1000 * np.abs(tr.pair_residual_s[tr.usable]).max()),
            "reliable_fraction_common13": float(tr.reliable[tr.usable][:, 2:].mean()),
            "filled_fraction_common13": float(tr.filled[tr.usable][:, 2:].mean()),
            "sources": tr.sources,
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--output", type=Path, help="write the description as JSON")
    args = ap.parse_args(argv)
    info = describe(args.root)
    for name, t in info["takes"].items():
        print(f"{name:34s} usable {t['usable_frames']:4d}/{t['frames_29_97fps']:4d}  test windows {t['test_windows']:3d}  "
              f"train windows {t['train_windows_stride5']:4d}  max |pair| {t['max_abs_pair_residual_ms']:.1f} ms  "
              f"reliable {100 * t['reliable_fraction_common13']:.1f}%  filled {100 * t['filled_fraction_common13']:.1f}%")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(info, indent=1) + "\n")


if __name__ == "__main__":
    main()
