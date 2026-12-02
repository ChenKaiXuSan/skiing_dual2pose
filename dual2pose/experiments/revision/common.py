"""Shared data access and metrics for the journal-revision control experiments.

All experiments read the verified raw pose caches (``<cache>/<dataset>/<split>``:
left.npy, right.npy, target.npy, samples.jsonl) and score in the per-frame body
coordinates of the training protocol, on the common 13 joints, with no output
alignment except where a metric says so.

Per-sample metric values are kept so that results can be aggregated by the
independent unit of each dataset: the avatar-specific action sequence on Unity
and the run on Ski-PTZ-Pose.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from dual2pose.eval.main_baseline_data import load_cache
from dual2pose.eval.pa_mpjpe import pa_joint_errors
from dual2pose.eval.pose_metrics import common13_pose
from dual2pose.trainer.canonicalize import canonicalize_pose_torch

CANONICAL_KWARGS = {
    "unity": {},
    "ski": {"left_hip": 4, "right_hip": 5, "neck": 12, "enforce_face_z_positive": False},
}
METRICS = ("mpjpe", "pa_mpjpe", "n_mpjpe", "bone_scaled_mpjpe", "acceleration_error")
# Skeleton edges in common-13 order (shoulders 0/1, elbows 2/3, hips 4/5, knees 6/7,
# feet 8/9, right/left hand 10/11, neck 12): FILTER_SKELETON_CONNECTIONS minus the eyes.
BONES13 = ((12, 0), (0, 2), (2, 11), (12, 1), (1, 3), (3, 10),
           (12, 4), (12, 5), (4, 6), (6, 8), (5, 7), (7, 9))


def _comparable(config: dict) -> dict:
    """Configuration as stored in metrics.json, without the code hashes (they change with any edit)."""
    return {k: v for k, v in json.loads(json.dumps(config)).items() if k != "source_sha256"}


def finished_run(output: Path, config: dict) -> bool:
    """Whether ``output`` already holds a finished run of ``config``.

    False when there is no metrics.json (nothing there, or an interrupted run that is then
    restarted from the beginning). True only when metrics.json records status "complete" and
    the same configuration. Anything else in the place of the requested run, such as a smoke
    run or a run with another epoch budget, raises instead of being reused.
    """
    path = Path(output) / "metrics.json"
    if not path.exists():
        return False
    metrics = json.loads(path.read_text())
    if metrics.get("status") == "complete" and _comparable(metrics.get("configuration", {})) == _comparable(config):
        return True
    raise RuntimeError(f"{output} holds a run with status {metrics.get('status')!r} or other settings than the "
                       "requested one; move it away or choose another --output")


def require_finished_run(run_dir: Path, **expected) -> dict:
    """metrics.json of a finished, non-smoke run whose configuration has the given values."""
    path = Path(run_dir) / "metrics.json"
    if not path.exists():
        raise RuntimeError(f"Run not finished (no metrics.json): {run_dir}")
    metrics = json.loads(path.read_text())
    config = metrics.get("configuration", {})
    wrong = {k: config.get(k) for k, v in expected.items() if config.get(k) != v}
    if metrics.get("status") != "complete" or config.get("smoke_steps", 0) or wrong:
        raise RuntimeError(f"Run is not a finished run of the requested kind: {run_dir} "
                           f"(status {metrics.get('status')!r}, smoke_steps {config.get('smoke_steps')}, "
                           f"differing {wrong})")
    return metrics


def read_groups(cache_dir: Path, dataset: str) -> list[str]:
    """One label per cached sample naming its independent source sequence."""
    labels = []
    for line in (Path(cache_dir) / "samples.jsonl").read_text().splitlines():
        record = json.loads(line)
        if dataset == "unity":
            labels.append(f"{record['person_id']}/{record['action_id']}")
        else:
            labels.append(f"subj{record['subj']}/seq{record['seq']}")
    return labels


@torch.no_grad()
def canonicalize_arrays(arrays, dataset: str, chunk: int = 16384):
    """Per-frame body coordinates for (left, right, target); independent of batching."""
    kwargs = CANONICAL_KWARGS[dataset]
    out = []
    for array in arrays:
        parts = [canonicalize_pose_torch(array[i:i + chunk], **kwargs, mode="per_frame")[0]
                 for i in range(0, len(array), chunk)]
        out.append(torch.cat(parts))
    return tuple(out)


def load_split(cache_root: Path, dataset: str, split: str, device):
    """Return canonical (left, right, target) tensors, group labels and the cache manifest."""
    cache_dir = Path(cache_root) / dataset / split
    arrays, manifest = load_cache(cache_dir, device)
    groups = read_groups(cache_dir, dataset)
    if len(groups) != len(arrays[0]):
        raise RuntimeError(f"Metadata count mismatch in {cache_dir}")
    return canonicalize_arrays(arrays, dataset), groups, manifest


def unity_action(group: str) -> str:
    """'female/Anim_Female_Skier_Braking' -> 'Braking' (avatar-independent action name)."""
    person, action = group.split("/", 1)
    for prefix in ("Anim_Female_Skier_", "Anim_Male_Skier_"):
        if action.startswith(prefix):
            return action[len(prefix):]
    raise ValueError(f"Unexpected Unity action id: {action}")


def select(arrays, groups, keep):
    """Subset canonical arrays and labels by a boolean list."""
    index = torch.as_tensor(np.flatnonzero(np.asarray(keep)), device=arrays[0].device)
    return tuple(a[index] for a in arrays), [g for g, k in zip(groups, keep) if k]


@torch.no_grad()
def per_sample_metrics(prediction, target):
    """Per-sample means (in metres) of the four reported errors on the common 13 joints.

    mpjpe              direct Euclidean error, no alignment.
    pa_mpjpe           after a per-frame similarity fit (proper rotation, scale, translation).
    n_mpjpe            after a per-frame optimal scalar scale only (no rotation, no translation).
    bone_scaled_mpjpe  after rescaling each predicted frame by the ratio of reference to
                       predicted mean bone length (no rotation, no translation).
    acceleration_error error of second temporal differences, per sampled frame squared.
    """
    p, g = common13_pose(prediction), common13_pose(target)
    mpjpe = torch.linalg.vector_norm(p - g, dim=-1).mean(dim=(1, 2))
    scale = (p * g).sum(dim=(-1, -2)) / (p * p).sum(dim=(-1, -2)).clamp_min(1e-12)
    n_mpjpe = torch.linalg.vector_norm(scale[..., None, None] * p - g, dim=-1).mean(dim=(1, 2))
    start = torch.as_tensor([a for a, _ in BONES13], device=p.device)
    end = torch.as_tensor([b for _, b in BONES13], device=p.device)
    bone_p = torch.linalg.vector_norm(p[..., start, :] - p[..., end, :], dim=-1).mean(dim=-1)
    bone_g = torch.linalg.vector_norm(g[..., start, :] - g[..., end, :], dim=-1).mean(dim=-1)
    bone_scale = bone_g / bone_p.clamp_min(1e-12)
    bone_scaled = torch.linalg.vector_norm(bone_scale[..., None, None] * p - g, dim=-1).mean(dim=(1, 2))
    accel = torch.linalg.vector_norm(
        (p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]) - (g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]), dim=-1
    ).mean(dim=(1, 2))
    pa = pa_joint_errors(p.cpu().numpy(), g.cpu().numpy())[0].mean(axis=(1, 2))
    return {
        "mpjpe": mpjpe.double().cpu().numpy(),
        "pa_mpjpe": pa,
        "n_mpjpe": n_mpjpe.double().cpu().numpy(),
        "bone_scaled_mpjpe": bone_scaled.double().cpu().numpy(),
        "acceleration_error": accel.double().cpu().numpy(),
    }


@torch.no_grad()
def evaluate_function(function, arrays, batch_size: int = 256):
    """Apply ``function(left, right) -> prediction`` and return per-sample metric arrays."""
    left, right, target = arrays
    parts = {name: [] for name in METRICS}
    for start in range(0, len(left), batch_size):
        stop = start + batch_size
        values = per_sample_metrics(function(left[start:stop], right[start:stop]), target[start:stop])
        for name in METRICS:
            parts[name].append(values[name])
    return {name: np.concatenate(parts[name]) for name in METRICS}


def summarize(per_sample, groups):
    """Overall and per-group means in millimetres."""
    labels = sorted(set(groups))
    index = np.asarray([labels.index(g) for g in groups])
    counts = np.bincount(index, minlength=len(labels))
    summary = {"sample_count": int(len(groups)), "per_group": {}}
    for name in METRICS:
        values = np.asarray(per_sample[name], dtype=np.float64) * 1000.0
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {name}")
        summary[name] = float(values.mean())
        sums = np.bincount(index, weights=values, minlength=len(labels))
        for label, total, count in zip(labels, sums, counts):
            summary["per_group"].setdefault(label, {"sample_count": int(count)})[name] = float(total / count)
    return summary
