"""Expand the fixed split indices in ``splits/`` into the index files read by the loaders.

``splits/`` records which sequences, runs and camera pairs belong to each partition, with
no file paths. The loaders read index files in which every entry also names the
directories of its inputs under a data root. This script writes those index files:

    python tools/split_index.py expand unity --fold 0 --output <unity index file>
    python tools/split_index.py expand ski --output <ski index file>
    python tools/split_index.py check

The loaders expect the Unity file at
``<unity root>/index_mapping/use_layer_camera_filter_disabled/camera_pairs_by_action_folds/fold_00.json``
and the Ski-PTZ-Pose file at ``<ski root>/index_mapping/ski_pose_ptz_index_mapping.json``.

Paths are written under ``--root``. Its default is the root named by
``index_path_rewrite_from`` in ``configs/dual2pose.yaml``, which the loaders map onto the
configured data root (``DUAL2POSE_UNITY_ROOT``, ``DUAL2POSE_SKI_ROOT``), so that root does
not have to exist. With the default root, the Unity fold 0 and Ski-PTZ-Pose outputs are
byte-identical to the index files used for the paper; ``check`` verifies this against the
SHA-256 recorded in ``splits/``, which is also the ``index_sha256`` stored in the cache
manifests. Unity fold 1 is not used in the paper and has no recorded hash. Only the
standard library is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "splits"
KPT_VARIANTS = ("character", "pole", "ski")


def recorded_root(dataset: str) -> str:
    """Root embedded in the archived index of ``dataset`` ('unity' or 'ski_pose_ptz')."""
    section = None
    for line in (REPO / "configs/dual2pose.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("  ") and not line.startswith("   ") and line.rstrip().endswith(":"):
            section = line.strip()[:-1]
        elif section == dataset and line.strip().startswith("index_path_rewrite_from:"):
            return line.split(":", 1)[1].split("#", 1)[0].strip()
    raise KeyError(f"index_path_rewrite_from of {dataset} not found in configs/dual2pose.yaml")


def load(name: str) -> dict:
    return json.loads((SPLITS / name).read_text(encoding="utf-8"))


def unity_entry(root: str, sequence: str, cam1: str, cam2: str) -> dict:
    person, action = sequence.split("/", 1)
    base = f"{root}/data_pole_ski/{person}/{action}"
    sam3d = f"{root}/sam3d_body_results/modalities_from_sam3d/{person}/{action}"
    sam3 = f"{root}/sam3_results/inference/{person}/{action}/frames"
    kpt2d = [f"{base}/kpt2d/{cam.replace('capture_', '', 1)}" for cam in (cam1, cam2)]
    return {
        "person_id": person, "action_id": action, "cam1_id": cam1, "cam2_id": cam2,
        "label_path": f"{base}/meta/sequence.json",
        "cam1_frames_dir": f"{base}/frames/{cam1}",
        "cam2_frames_dir": f"{base}/frames/{cam2}",
        "sequence_meta_path": f"{base}/meta/sequence.json",
        "joint_names_path": f"{base}/meta/joint_names.json",
        "cam1_kpt2d_dir": f"{kpt2d[0]}/character",
        "cam2_kpt2d_dir": f"{kpt2d[1]}/character",
        "kpt3d_dir": f"{base}/kpt3d/character",
        "cam1_kpt2d_dirs": {v: f"{kpt2d[0]}/{v}" for v in KPT_VARIANTS},
        "cam2_kpt2d_dirs": {v: f"{kpt2d[1]}/{v}" for v in KPT_VARIANTS},
        "kpt3d_dirs": {v: f"{base}/kpt3d/{v}" for v in KPT_VARIANTS},
        "sam3d_cam1_kpt2d_dir": f"{sam3d}/kpt2d/{cam1}",
        "sam3d_cam2_kpt2d_dir": f"{sam3d}/kpt2d/{cam2}",
        "sam3d_cam1_kpt3d_dir": f"{sam3d}/kpt3d/{cam1}",
        "sam3d_cam2_kpt3d_dir": f"{sam3d}/kpt3d/{cam2}",
        "sam3_cam1_mask_ski_dir": f"{sam3}/{cam1}/ski",
        "sam3_cam2_mask_ski_pole_dir": f"{sam3}/{cam2}/ski_pole",
    }


def unity_index_text(fold: int, root: str | None = None):
    """Yield the text of the Unity index file of one fold, in pieces."""
    split = load("unity_folds.json")
    partitions = split["folds"][str(fold)]
    root = root or recorded_root("unity")
    pairs = list(combinations(split["cameras"], 2))
    yield "{\n"
    for name in ("train", "val", "test"):
        yield f'  "{name}": [\n'
        separator = ""
        for sequence in partitions[name]:
            for cam1, cam2 in pairs:
                text = json.dumps(unity_entry(root, sequence, cam1, cam2), ensure_ascii=False, indent=2)
                yield separator + "    " + text.replace("\n", "\n    ")
                separator = ",\n"
        yield "\n  ],\n"
    counts = {name: len(partitions[name]) * len(pairs) for name in ("train", "val", "test")}
    tail = {
        "val_actions": sorted(s.split("/", 1)[1] for s in partitions["val"]),
        "test_actions": sorted(s.split("/", 1)[1] for s in partitions["test"]),
        "ratio": "7/2/1",
        "_metadata": {"strategy": "by_action", "fold_idx": int(fold), "num_train": counts["train"],
                      "num_val": counts["val"], "num_test": counts["test"], "total": sum(counts.values())},
    }
    yield json.dumps(tail, ensure_ascii=False, indent=2)[2:]


def ski_entries(split: dict, partition: str):
    """(subject, run, cam1, cam2) of every entry of a partition, in index order."""
    for run in split[partition]:
        for cam1, cam2 in run["camera_pairs"]:
            yield run["subject"], run["run"], cam1, cam2


def ski_index_text(root: str | None = None):
    """Yield the text of the Ski-PTZ-Pose index file."""
    split = load("ski_ptz_pose.json")
    root = root or recorded_root("ski_pose_ptz")
    payload = {"train": [], "val": [], "test": []}
    for partition in ("train", "test"):
        for subject, run, cam1, cam2 in ski_entries(split, partition):
            frames = f"{root}/data/{partition}/seq_{run:03d}"
            poses = f"{root}/sam3d_body_results/inference/{partition}/seq_{run:03d}"
            payload[partition].append({
                "subject_id": str(subject), "sequence_id": str(run), "cam1_id": cam1, "cam2_id": cam2,
                "labels_h5": f"{root}/data/{partition}/labels.h5",
                "cam1_frames_dir": f"{frames}/cam_{cam1:02d}",
                "cam2_frames_dir": f"{frames}/cam_{cam2:02d}",
                "cam1_sam3d_kpt2d_dir": f"{poses}/cam_{cam1:02d}",
                "cam2_sam3d_kpt2d_dir": f"{poses}/cam_{cam2:02d}",
                "cam1_sam3d_kpt3d_dir": f"{poses}/cam_{cam1:02d}",
                "cam2_sam3d_kpt3d_dir": f"{poses}/cam_{cam2:02d}",
                # Directory of the constructed reference of the earlier protocol. The loader
                # requires the key; the protocol of the paper reads the annotations in labels_h5.
                "pesudo_gt_kpt3d_dir": f"{root}/pseudo_gt_exports/{partition}/seq{run}_subj{subject}",
            })
    payload["_metadata"] = {
        "data_root": f"{root}/data",
        "pseudo_gt_root": f"{root}/pseudo_gt_exports",
        "sam3d_root": f"{root}/sam3d_body_results/inference",
        "cam_pairs": "all_combinations",
        "num_train": len(payload["train"]), "num_val": 0, "num_test": len(payload["test"]),
        "index_mapping_file": f"{root}/index_mapping/ski_pose_ptz_index_mapping.json",
    }
    yield json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def emit(pieces, output: Path | None = None) -> str:
    """Write the pieces to ``output`` (if given) and return the SHA-256 of the text."""
    digest = hashlib.sha256()
    handle = output.open("x", encoding="utf-8", newline="") if output else None
    try:
        for piece in pieces:
            digest.update(piece.encode("utf-8"))
            if handle:
                handle.write(piece)
    finally:
        if handle:
            handle.close()
    return digest.hexdigest()


def recorded_hashes() -> dict:
    """{name: (recorded SHA-256, Unity fold or None for Ski-PTZ-Pose)} for the indices of the paper."""
    unity = load("unity_folds.json")["folds"]
    hashes = {f"unity fold {fold}": (unity[fold]["index_sha256"], int(fold))
              for fold in sorted(unity) if "index_sha256" in unity[fold]}
    hashes["ski"] = (load("ski_ptz_pose.json")["index_sha256"], None)
    return hashes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    expand = commands.add_parser("expand", help="write a loader index file")
    expand.add_argument("dataset", choices=("unity", "ski"))
    expand.add_argument("--fold", type=int, default=0, choices=(0, 1), help="Unity fold; the paper uses 0")
    expand.add_argument("--output", type=Path, required=True, help="index file to write; must not exist")
    expand.add_argument("--root", help="root written into the paths (default: the recorded root)")
    commands.add_parser("check", help="compare every expansion with the recorded SHA-256")
    args = parser.parse_args(argv)

    if args.command == "expand":
        if args.output.exists():
            print(f"not overwriting existing file: {args.output}")
            return 2
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.dataset == "unity":
            digest = emit(unity_index_text(args.fold, args.root), args.output)
            expected = load("unity_folds.json")["folds"][str(args.fold)].get("index_sha256")
        else:
            digest = emit(ski_index_text(args.root), args.output)
            expected = load("ski_ptz_pose.json")["index_sha256"]
        print(f"wrote {args.output}\nsha256 {digest}")
        if args.root is not None:
            print("a root other than the recorded one changes the hash; "
                  "cache manifests that record index_sha256 will not match this file")
        elif expected is None:
            print("no hash is recorded for this fold (not used in the paper)")
        elif digest != expected:
            print(f"MISMATCH: recorded sha256 is {expected}")
            return 1
        else:
            print("matches the recorded sha256")
        return 0

    failed = False
    for name, (expected, fold) in recorded_hashes().items():
        digest = emit(ski_index_text() if fold is None else unity_index_text(fold))
        status = "ok" if digest == expected else "MISMATCH"
        failed |= digest != expected
        print(f"{name}: {status} {digest}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
