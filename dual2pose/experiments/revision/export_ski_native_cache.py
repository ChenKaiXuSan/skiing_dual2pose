"""Export a Ski-PTZ-Pose raw pose cache whose reference is the dataset's own 3D annotation.

The original pipeline scored against a reference built by aligning the six per-camera
annotations with fixed similarity transforms and taking their joint-wise median. The
per-camera annotations of a frame are the same 3D pose in different camera frames
(exactly rigidly related), so after per-frame body-frame canonicalization any one of
them gives the same pose. This exporter therefore uses the annotation of the first
camera of each pair, on every frame annotated in both cameras.

Everything else is unchanged from the original loader: the frame filters (images
present, SAM3D detection present in both views), the uniform resampling to 30 shared
frames, the SAM3D joint selection and the 17-to-13 joint mapping of the reference.
The cache layout matches dual2pose.eval.main_baseline_data so the existing in-memory
runners can read it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from dual2pose.config import load_config
from dual2pose.dataloader.ski_poseptz_dataset_dual_view import LabeledSkiPosePTZDataset
from dual2pose.eval.eval_ski_poseptz import _collate_ski_poseptz_batch
from dual2pose.eval.main_baseline_data import ROOT, sha256, write_json


class NativeReferenceSkiDataset(LabeledSkiPosePTZDataset):
    """Same samples and inputs as the original loader, with the native annotation as reference."""

    def __init__(self, *args, **kwargs):
        self._labels = {}
        self._current = None
        self.common_frame_counts = []
        super().__init__(*args, **kwargs)

    def _native(self, labels_h5: str):
        if labels_h5 not in self._labels:
            with h5py.File(labels_h5, "r") as handle:
                seq = handle["seq"][:].astype(int).ravel()
                cam = handle["cam"][:].astype(int).ravel()
                frame = handle["frame"][:].astype(int).ravel()
                pose = handle["3D"][:].reshape(len(seq), 17, 3).astype(np.float32)
            rows = {}
            for row, key in enumerate(zip(seq, cam, frame)):
                rows[tuple(int(v) for v in key)] = row
            self._labels[labels_h5] = (rows, pose)
        return self._labels[labels_h5]

    def _load_pseudo_gt_npz(self, pseudo_gt_dir):  # reference source override
        cfg = self._current
        rows, pose = self._native(str(cfg["labels_h5"]))
        seq, cam1, cam2 = int(cfg["sequence_id"]), int(cfg["cam1_id"]), int(cfg["cam2_id"])
        frames1 = {f for (s, c, f) in rows if s == seq and c == cam1}
        frames2 = {f for (s, c, f) in rows if s == seq and c == cam2}
        frames = sorted(frames1 & frames2)
        poses = np.stack([pose[rows[(seq, cam1, f)]] for f in frames]) if frames else np.zeros((0, 17, 3), np.float32)
        return {"frames": np.asarray(frames, dtype=np.int32), "poses": poses}

    def _build_samples(self, configs):
        samples = []
        for cfg in configs:
            self._current = cfg
            built = super()._build_samples([cfg])
            samples.extend(built)
            self.common_frame_counts.extend(len(s["frame_indices"]) for s in built)
        self._current = None
        return samples


def export(output: Path, splits, workers: int):
    config = load_config(ROOT / "configs/dual2pose.yaml")
    cfg = config.data.ski_pose_ptz
    index = Path(cfg.index_mapping_path)
    index_hash = sha256(index)
    for split in splits:
        dest = output / "ski" / split
        if (dest / "manifest.json").exists():
            print(f"exists, skipping: {dest}", flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        dataset = NativeReferenceSkiDataset(
            index, transform=None, load_frames=False, load_2d_kpt=False, load_3d_kpt=True,
            target_t=30, split=split, path_rewrite_from=str(cfg.index_path_rewrite_from),
            path_rewrite_to=str(cfg.root_path))
        count = len(dataset)
        arrays = {name: np.zeros((count, 30, 13, 3), np.float32) for name in ("left", "right", "target")}
        frames = np.zeros((count, 30), np.int64)
        loader = DataLoader(dataset, batch_size=4, shuffle=False, drop_last=False, num_workers=workers,
                            collate_fn=_collate_ski_poseptz_batch)
        offset = 0
        with (dest / "samples.jsonl").open("w") as meta_file:
            for batch in loader:
                size = len(batch["kpt3d_gt"])
                tensors = (batch["kpt3d_sam"]["cam1"], batch["kpt3d_sam"]["cam2"], batch["kpt3d_gt"])
                for name, tensor in zip(arrays, tensors):
                    values = tensor.numpy().astype(np.float32, copy=False)
                    if values.shape != (size, 30, 13, 3) or not np.isfinite(values).all():
                        raise RuntimeError(f"Invalid pose in ski/{split}/{offset}: {name}")
                    arrays[name][offset:offset + size] = values
                frames[offset:offset + size] = batch["frame_indices"].numpy()
                for i in range(size):
                    record = {"index": offset + i}
                    for key, values in batch["meta"].items():
                        value = values[i]
                        record[key] = value.item() if torch.is_tensor(value) else value
                    record["common_frames"] = int(dataset.common_frame_counts[offset + i])
                    meta_file.write(json.dumps(record) + "\n")
                offset += size
        if offset != count:
            raise RuntimeError("Incomplete cache")
        for name, values in arrays.items():
            np.save(dest / f"{name}.npy", values)
        np.save(dest / "frames.npy", frames)
        files = [f"{name}.npy" for name in arrays] + ["frames.npy", "samples.jsonl"]
        write_json(dest / "manifest.json", {
            "dataset": "ski", "split": split, "sample_count": count, "time_window": 30, "num_joints": 13,
            "representation": "raw_pre_batch_canonicalization",
            "reference": "native 3D annotation of the first camera of each pair (dataset labels.h5)",
            "index": str(index), "index_sha256": index_hash,
            "config_sha256": sha256(ROOT / "configs/dual2pose.yaml"),
            "export_code_sha256": sha256(__file__),
            "common_frames_min_max": [int(min(dataset.common_frame_counts)), int(max(dataset.common_frame_counts))],
            "files": {name: sha256(dest / name) for name in files}})
        print(f"ski/{split}: {count} entries, common frames per entry "
              f"{min(dataset.common_frame_counts)}-{max(dataset.common_frame_counts)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="new cache root; ski/<split> is created inside")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    export(arguments.output, arguments.splits, arguments.workers)
